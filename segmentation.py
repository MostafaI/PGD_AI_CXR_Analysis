import torch 
import pydicom 
import os
import cv2
import scipy.signal
from scipy.ndimage import gaussian_filter
import torchvision.transforms.functional as TF
from PIL import Image
from segmentation_utils import *


def get_path_from_df(df, idx, im_dir_dicom, out_dir):
    patient_id = df.iloc[idx]["patient_id"]
    day_id = str(df.iloc[idx]["day_id"])
    xray_label = df.iloc[idx]["xray"]
    img_type = df.iloc[idx]["ltx_type"]  # Retrieve the img_type (ltx_type)
    pao2_fio2 = df.iloc[idx]['pao2_fio2']
    im_name = df.iloc[idx]['im_name']
    dicom_file_path = os.path.join(im_dir_dicom, patient_id, day_id, im_name)
    out_folder = os.path.join(out_dir, patient_id, day_id)
    return dicom_file_path, out_folder


def load_model(model_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Instantiate your model with the same parameters used during training.
    model = pspnet(n_classes=2, input_size=(256, 256))
    checkpoint = torch.load(model_path, map_location=device)# , weights_only=True)
    model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()
    return model

def segment_image_from_dicom(mask_model, dicom_file_path, image_size=224):
    def inference(model, image_np, device='cuda', original_shape=True):
        model.eval()
        # model.to(device)
        # Load the original image to get its dimensions (assumed grayscale)
        orig_h, orig_w = image_np.shape  # original height and width
        # Preprocess the image
        image_tensor = preprocess_image(image_np, new_size=256)
        # Add a batch dimension: shape becomes [1, 1, H, W]
        image_tensor1 = image_tensor.unsqueeze(0).to(device)
        with torch.no_grad():
            # Forward pass: model outputs raw logits
            output = model(image_tensor1)
            # Apply sigmoid to get probabilities
            output = torch.sigmoid(output)
            # Threshold to obtain binary masks (adjust threshold if needed)
            output_binary = (output > 0.5).float()
            # Remove batch dimension; shape becomes [2, H, W]
            segmentation = output.squeeze(0).cpu().numpy()
            # segmentation = output_binary.squeeze(0).cpu().numpy()
        # Resize each channel of the segmentation back to the original image size
        if original_shape:
            restored_segmentation = np.zeros((segmentation.shape[0], orig_h, orig_w), dtype=segmentation.dtype)
            for i in range(segmentation.shape[0]):
                restored_segmentation[i] = cv2.resize(
                    segmentation[i], (orig_w, orig_h), interpolation=cv2.INTER_NEAREST
                )
            segmentation_tensor = torch.from_numpy(restored_segmentation).float()
        else:
            segmentation_tensor = torch.from_numpy(segmentation).float()
        return segmentation_tensor
        
    def preprocess_image(image_np, new_size=-1):
        # Apply CLAHE equalization
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        cl1 = cv2.equalizeHist(image_np)
        cl2 = clahe.apply(cl1)
        if new_size != -1:
            image_eq = Image.fromarray(cl2).convert('L')
            image_eq = image_eq.resize((new_size, new_size))
        else:
            image_eq = cl2
        # Convert to numpy float32 in [0,1]
        imn = np.array(image_eq).astype(np.float32) / 255.0
        # Apply Gaussian filter before edge detection if image is non-empty
        if imn.max() > 0:
            imn_filtered = gaussian_filter(imn, sigma=0.25)  # adjust sigma as needed
            # Compute gradients
            gx = np.array([[1, 0, -1]])
            gy = gx.T
            imx = scipy.signal.convolve(imn_filtered, gx, mode='same')
            imy = scipy.signal.convolve(imn_filtered, gy, mode='same')
            im_gradient = np.sqrt(imx**2 + imy**2)
            # Normalize gradient and image
            im_gradient = (im_gradient - im_gradient.min()) / (im_gradient.max() + 1e-8)
            imn = (imn - imn.min()) / (imn.max() + 1e-8)
            image_enhanced = (im_gradient + imn) / 2
        else:
            image_enhanced = imn
        # Convert the enhanced image to tensor (shape: [1, H, W])
        image_tensor = TF.to_tensor(image_enhanced).float()
        return image_tensor
    dicom = pydicom.dcmread(dicom_file_path)
    img_array = dicom.pixel_array.astype(np.float32)
    img_array -= img_array.min()
    img_array /= img_array.max()
    img_array = (img_array * 255).astype(np.uint8)
    image_tensor = preprocess_image(img_array)
    segmentation_mask = inference(mask_model, img_array, device='cuda', original_shape=True)
    return image_tensor, segmentation_mask.numpy()