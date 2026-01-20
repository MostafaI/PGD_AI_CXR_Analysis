import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms as tfs
import cv2
from PIL import Image
import pandas as pd
import os
import pydicom
from utils import progress_callback
import glob
import random


def get_image_from_dicom(dicom_file_path, im_dir_dicom ='', mask_dir='', image_size=256, mode='',transforms=None):
    # dicom_file_path: path for the dicom image
    # Optional: im_dir_dicom: Directory for all dicom images 
    # Optional: mask_dir: Directory for all dicom images 
    dicom = pydicom.dcmread(dicom_file_path)
    image = dicom.pixel_array.astype(np.float32)
    image = image.astype(np.float32)
    image -= image.min()
    image /= image.max() + 0.0001
    image = np.uint8(image * 255)
    if mask_dir != '': 
        mask_fname = dicom_file_path.replace(im_dir_dicom, mask_dir).replace(
            ".dcm", "___mask.npy"
        )
        mask = np.load(mask_fname)
        mask = mask[0] + mask[1]
        mask = (mask > 0.5).astype(np.uint8)  # Ensure binary mask
        # Apply mask
        image = crop_to_mask(image * mask, mask)
    # Equalize
    image = equalize_MI(image)
    image = Image.fromarray(image)
    if mode == "train":
        if transforms is None:
            image = image_augmentation(image)
        else:
            image = transforms(image)
    image = np.array(image)
    image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    image = cv2.resize(
        image,
        dsize=(image_size, image_size),
        interpolation=cv2.INTER_LINEAR,
    )
    image = image / 255.0
    image = image.transpose((2, 0, 1)).astype(np.float32)
    return image


def get_final_fio2(row):
    fio2_cols = [x for x in list(row.keys()) if "fio2" in x.lower()]
    mode_col = [x for x in list(row.keys()) if "mode" in x.lower()][0]
    lpm_col = [x for x in list(row.keys()) if "l/min" in x.lower()][0]
    for col in fio2_cols:
        val = row[col]
        if pd.notna(val) and val != 0:
            return val
    if "room" in row[mode_col].lower():
        return 21
    elif "nasal" in row[mode_col].lower():
        return 20 + 4 * row[lpm_col]
    else:
        print("fffffffff")
    return 0

def equalize_MI(image):
    # image is normalized from 0 to 1
    image = image.astype(np.float32)
    image -= image.min()
    image /= image.max() + 0.0001
    im2 = (image * 65535).astype(np.uint16)
    flat = im2.ravel()
    hist, bins = np.histogram(flat, bins=65535, range=[0, 65535])
    cdf = hist.cumsum()
    cdf_masked = np.ma.masked_equal(cdf, 0)
    cdf_min = cdf_masked.min()
    cdf_max = cdf_masked.max()
    cdf_normalized = (cdf_masked - cdf_min) / (cdf_max - cdf_min) * 65535
    cdf_final = np.ma.filled(cdf_normalized, 0)
    equalized_image = cdf_final[im2]
    equalized_image /= 65535.0
    return np.uint8(equalized_image * 255)


def crop_to_mask(image, mask, padding=5):
    if mask.sum() > 0:
        coords = cv2.findNonZero(mask)
        x, y, w, h = cv2.boundingRect(coords)
        # Apply padding
        x1 = max(x - padding, 0)
        y1 = max(y - padding, 0)
        x2 = min(x + w + padding, mask.shape[1])  # width is along axis=1
        y2 = min(y + h + padding, mask.shape[0])  # height is along axis=0
        return image[y1:y2, x1:x2]
    return image


def image_augmentation(image):
    img_aug = tfs.Compose(
        [
            tfs.RandomAffine(
                degrees=(-15, 15), translate=(0.05, 0.05), scale=(0.95, 1.05), fill=0
            )
        ]
    )  # pytorch 3.7: fillcolor --> fill
    image = img_aug(image)
    return image


class CheXpert(Dataset):
    r"""
    Reference:
        .. [1] Yuan, Zhuoning, Yan, Yan, Sonka, Milan, and Yang, Tianbao.
           "Large-scale robust deep auc maximization: A new surrogate loss and empirical studies on medical image classification."
           Proceedings of the IEEE/CVF International Conference on Computer Vision. 2021.
           https://arxiv.org/abs/2012.03173

    **Modified by Mostafa Ismail, PhD Candidate at the Funcational and Metabolic Imaging Group
        University of Pennsylvania, 2025
    """

    def __init__(
        self,
        csv_path,
        image_root_path="",
        mask_root_path=None,  # NEW
        test=False,  # NEW
        image_size=320,
        class_index=0,
        use_frontal=True,
        use_upsampling=True,
        flip_label=False,
        shuffle=True,
        seed=123,
        verbose=False,
        transforms=None,
        upsampling_cols=["Cardiomegaly", "Consolidation"],
        train_cols=[
            "Cardiomegaly",
            "Edema",
            "Consolidation",
            "Atelectasis",
            "Pleural Effusion",
        ],
        return_index=False,
        mode="train",
    ):

        # load data from csv
        print("Mostafa_V.2")  # NEW
        self.mask_root_path = mask_root_path  # NEW
        self.testmode = test
        self.image_root_path = image_root_path
        self.df = pd.read_csv(csv_path)
        self.df["Path"] = self.df["Path"].str.replace(
            "CheXpert-v1.0-small/", "", regex=True
        )
        self.df["Path"] = self.df["Path"].str.replace("CheXpert-v1.0/", "", regex=True)
        self.df["Path"] = self.df["Path"].str.replace("test", "", regex=True)

        self.version = "Mostafa_V.2"
        if use_frontal:
            if test:
                self.df["keep"] = self.df.Path.apply(
                    lambda x: True if "frontal" in x else False
                )
                self.df = self.df[self.df.keep]
            else:
                self.df = self.df[self.df["Frontal/Lateral"] == "Frontal"]

        # upsample selected cols
        if use_upsampling:
            assert isinstance(upsampling_cols, list), "Input should be list!"
            sampled_df_list = []
            for col in upsampling_cols:
                print("Upsampling %s..." % col)
                sampled_df_list.append(self.df[self.df[col] == 1])
            self.df = pd.concat([self.df] + sampled_df_list, axis=0)

        # impute missing values
        for col in train_cols:
            if col in ["Edema", "Atelectasis"]:
                self.df[col].replace(-1, 1, inplace=True)
                self.df[col].fillna(0, inplace=True)
            elif col in ["Cardiomegaly", "Consolidation", "Pleural Effusion"]:
                self.df[col].replace(-1, 0, inplace=True)
                self.df[col].fillna(0, inplace=True)
            elif col in [
                "No Finding",
                "Enlarged Cardiomediastinum",
                "Lung Opacity",
                "Lung Lesion",
                "Pneumonia",
                "Pneumothorax",
                "Pleural Other",
                "Fracture",
                "Support Devices",
            ]:  # other labels
                self.df[col].replace(-1, 0, inplace=True)
                self.df[col].fillna(0, inplace=True)
            else:
                self.df[col].fillna(0, inplace=True)

        self._num_images = len(self.df)

        # 0 --> -1
        if (
            flip_label and class_index != -1
        ):  # In multi-class mode we disable this option!
            self.df.replace(0, -1, inplace=True)

        # shuffle data
        if shuffle:
            data_index = list(range(self._num_images))
            np.random.seed(seed)
            np.random.shuffle(data_index)
            self.df = self.df.iloc[data_index]

        # assert class_index in [-1, 0, 1, 2, 3, 4], 'Out of selection!'
        assert (
            image_root_path != ""
        ), "You need to pass the correct location for the dataset!"

        if class_index == -1:  # 5 classes
            if verbose:
                print(
                    "Multi-label mode: True, Number of classes: [%d]" % len(train_cols)
                )
                print("-" * 30)
            self.select_cols = train_cols
            self.value_counts_dict = {}
            for class_key, select_col in enumerate(train_cols):
                class_value_counts_dict = self.df[select_col].value_counts().to_dict()
                self.value_counts_dict[class_key] = class_value_counts_dict
        else:
            self.select_cols = [
                train_cols[class_index]
            ]  # this var determines the number of classes
            self.value_counts_dict = (
                self.df[self.select_cols[0]].value_counts().to_dict()
            )

        self.mode = mode
        self.class_index = class_index
        self.image_size = image_size
        self.transforms = transforms
        self.return_index = return_index

        self._images_list = [
            image_root_path + path for path in self.df["Path"].tolist()
        ]
        if class_index != -1:
            self.targets = self.df[train_cols].values[:, class_index].tolist()
        else:
            self.targets = self.df[train_cols].values.tolist()

        if True:
            if class_index != -1:
                if flip_label:
                    self.imratio = self.value_counts_dict[1] / (
                        self.value_counts_dict[-1] + self.value_counts_dict[1]
                    )
                    if verbose:
                        print("-" * 30)
                        print(
                            "Found %s images in total, %s positive images, %s negative images"
                            % (
                                self._num_images,
                                self.value_counts_dict[1],
                                self.value_counts_dict[-1],
                            )
                        )
                        print(
                            "%s(C%s): imbalance ratio is %.4f"
                            % (self.select_cols[0], class_index, self.imratio)
                        )
                        print("-" * 30)
                else:
                    self.imratio = self.value_counts_dict[1] / (
                        self.value_counts_dict[0] + self.value_counts_dict[1]
                    )
                    if verbose:
                        print("-" * 30)
                        print(
                            "Found %s images in total, %s positive images, %s negative images"
                            % (
                                self._num_images,
                                self.value_counts_dict[1],
                                self.value_counts_dict[0],
                            )
                        )
                        print(
                            "%s(C%s): imbalance ratio is %.4f"
                            % (self.select_cols[0], class_index, self.imratio)
                        )
                        print("-" * 30)
            else:
                imratio_list = []
                for class_key, select_col in enumerate(train_cols):
                    try:
                        imratio = self.value_counts_dict[class_key][1] / (
                            self.value_counts_dict[class_key][0]
                            + self.value_counts_dict[class_key][1]
                        )
                    except:
                        if len(self.value_counts_dict[class_key]) == 1:
                            only_key = list(self.value_counts_dict[class_key].keys())[0]
                            if only_key == 0:
                                self.value_counts_dict[class_key][1] = 0
                                imratio = 0  # no postive samples
                            else:
                                self.value_counts_dict[class_key][1] = 0
                                imratio = 1  # no negative samples

                    imratio_list.append(imratio)
                    if verbose:
                        # print ('-'*30)
                        print(
                            "Found %s images in total, %s positive images, %s negative images"
                            % (
                                self._num_images,
                                self.value_counts_dict[class_key][1],
                                self.value_counts_dict[class_key][0],
                            )
                        )
                        print(
                            "%s(C%s): imbalance ratio is %.4f"
                            % (select_col, class_key, imratio)
                        )
                        print()
                        # print ('-'*30)
                self.imratio = np.mean(imratio_list)
                self.imratio_list = imratio_list

    @property
    def class_counts(self):
        return self.value_counts_dict

    @property
    def imbalance_ratio(self):
        return self.imratio

    @property
    def num_classes(self):
        return len(self.select_cols)

    @property
    def data_size(self):
        return self._num_images

    # --------------------

    def __len__(self):
        return self._num_images

    def __getitem__(self, idx):
        image_path = self._images_list[idx]
        image = cv2.imread(image_path, 0)
        if self.mask_root_path:
            # Construct mask path
            rel_path = image_path.replace(self.image_root_path, "")
            mask_path = os.path.join(self.mask_root_path, rel_path)
            if self.testmode:
                mask_path = image_path.replace(
                    self.image_root_path, self.mask_root_path
                )
            if not os.path.exists(mask_path):
                raise FileNotFoundError(f"Mask not found for {image_path}")
            mask = cv2.imread(mask_path, 0)  # Load in grayscale
            mask = (mask > 127).astype(np.uint8)  # Ensure binary mask
            # Apply mask
            image = crop_to_mask(image * mask, mask)
            # Equalize
            image = equalize_MI(image)

        image = Image.fromarray(image)
        if self.mode == "train":
            if self.transforms is None:
                image = image_augmentation(image)
            else:
                image = self.transforms(image)
        image = np.array(image)

        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        image = cv2.resize(
            image,
            dsize=(self.image_size, self.image_size),
            interpolation=cv2.INTER_LINEAR,
        )
        image = image / 255.0
        image = image.transpose((2, 0, 1)).astype(np.float32)
        if self.class_index != -1:  # multi-class mode
            label = np.array(self.targets[idx]).reshape(-1).astype(np.float32)
        else:
            label = np.array(self.targets[idx]).reshape(-1).astype(np.float32)
        if self.return_index:
            return image, label, idx
        return image, label


class PennDataset(Dataset):
    def __init__(
        self,
        df,
        im_dir_dicom,
        mask_dir,
        device="cuda",
        transforms=None,
        apply_augmentation=True,
        normalize=True,
        image_size=224,
        mode="train",
    ):
        """
        Args:
            df (pd.DataFrame): DataFrame containing patient data.
            im_dir_dicom (str): Directory where DICOM images are stored.
            mask_model (torch.nn.Module): Pre-trained segmentation model.
            device (str): Device to run mask inference.
            transform (callable, optional): Optional transform to be applied on a sample.
            apply_augmentation (bool): If True, applies data augmentation.
            normalize (bool): If True, applies normalization.
        """
        self.df = df
        self.im_dir_dicom = im_dir_dicom
        self.transforms = transforms
        self.apply_augmentation = apply_augmentation
        self.normalize = normalize
        self.device = device
        self.mask_dir = mask_dir
        self.image_size = image_size
        self.mode = mode

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # Get patient info
        patient_id = self.df.iloc[idx]["patient_id"]
        day_id = str(self.df.iloc[idx]["day_id"])
        day    =     self.df.iloc[idx]["day"]
        xray_label = self.df.iloc[idx]["xray"]
        pao2_fio2  = self.df.iloc[idx]["pao2_fio2"]
        file_name  = self.df.iloc[idx]["im_name"]
        dicom_path = os.path.join(self.im_dir_dicom, patient_id, day_id, file_name)
        image = get_image_from_dicom(dicom_path, 
                                     im_dir_dicom =self.im_dir_dicom, 
                                     mask_dir=self.mask_dir,
                                     image_size = self.image_size,
                                     mode=self.mode,
                                     transforms = self.transforms)
        return (
            image,
            torch.tensor(xray_label, dtype=torch.float32),
            pao2_fio2,
            patient_id,
            day_id,
            day,
            dicom_path
        )


def get_penn_data(
    im_dir_dicom="/media/Mostafa12TB/CXRs/PGD-paper-2024/Images",
    death_sheet_path="/home/mostafaismail/Desktop/codes/code/Projects/PGD/2025-Feb/Death/death.xlsx",
    data_path="/media/Mostafa12TB/CXRs/PGD-paper-2024/PGD_paper_data_updated_corrected.xlsx",
    return_long = True
):

    df_death = pd.read_excel(death_sheet_path)
    retransplant_patients = df_death[
        df_death["Did the subject experience death or retransplant while on study?"]
        == "Retransplant\xa0(2)"
    ].MRN
    df = pd.read_excel(data_path)
    for day in range(4):
        pao2_col = f"Day {day} - Lowest PaO2 (mmHg)"
        sao2_col = f"Day {day} - Lowest SaO2 (if no ABGs available) (%)"
        fio2_col = f"Day {day} - FiO2 (%)"
        final_fio2_col = f"final_fio2_{day}"
        ratio_col = f"pao2_fio2_{day}"
        mode_col = f"Day {day} - Mode of Ventilation/Oxygen Delivery"
        flow_rate = f"Day {day} - Flow Rate (L/min).1"

        fio2_col = f"Day {day} - FiO2 (%)"
        fio2_cols = [
            fio2_col,
            fio2_col + ".1",
            fio2_col + ".2",
            fio2_col + ".3",
            mode_col,
            flow_rate,
        ]
        df[final_fio2_col] = df[fio2_cols].apply(get_final_fio2, axis=1)
        df[ratio_col] = np.where(
            (df[pao2_col].notna())
            & (df[final_fio2_col].notna())
            & (df[pao2_col] != 0)
            & (df[final_fio2_col] != 0),
            df[pao2_col] / (df[final_fio2_col] / 100),
            np.nan,
        )
        # Use sao2 if pao2 is missing
        df[ratio_col] = np.where(
            df[ratio_col].isna() & df[sao2_col].notna() & df[sao2_col]
            != 0 & df[final_fio2_col].notna() & (df[final_fio2_col] > 0),
            (df[sao2_col] / (df[final_fio2_col] / 100.0) - 64.0) / 0.84,
            df[ratio_col],
        )

    mylist = ["mrn_new", "Transplant Type"]
    for day in range(4):
        mylist.append(f"pod{day}_a_new")
        mylist.append(f"pao2_fio2_{day}")
        mylist.append(f"Day {day} - Consensus")
        mylist.append(f"PGD Grade Day {day}")
    df = df[mylist]
    df = df.rename(
        columns={
            "mrn_new": "patient_id",
            "Transplant Type": "ltx_type",
            "pod0_a_new": "day_id_0",
            "pod1_a_new": "day_id_1",
            "pod2_a_new": "day_id_2",
            "pod3_a_new": "day_id_3",
            "Day 0 - Consensus": "xray_0",
            "Day 1 - Consensus": "xray_1",
            "Day 2 - Consensus": "xray_2",
            "Day 3 - Consensus": "xray_3",
            "PGD Grade Day 0": "pgd_0",
            "PGD Grade Day 1": "pgd_1",
            "PGD Grade Day 2": "pgd_2",
            "PGD Grade Day 3": "pgd_3",
        }
    )
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # patients_to_ignore = ['MIM19311406' , 'MIM39230262', 'MIM43825527', 'MIM68077424', 'MIM87078057', 'MIM10032698']
    # df = df[~df.patient_id.isin(patients_to_ignore)].reset_index(drop=True)
    df = df[~df.patient_id.isin(retransplant_patients)].reset_index(drop=True)

    if not return_long: return df

    data = []
    for i in range(len(df)):
        row = df.iloc[i]
        progress_callback(i, len(df), "Loading")
        for day in range(4):
            i_ltx_type = row.ltx_type.strip().replace("\xa0", "")
            if (
                (i_ltx_type == "Both Lungs(3)")
                | (i_ltx_type == "Bilateral Lobar(6)")
                | (i_ltx_type == "Lung/Liver(7)")
                | (i_ltx_type == "Heart/Lung(4)")
            ):
                i_ltx_type = 0
            elif i_ltx_type == "Left Lung(2)":
                i_ltx_type = 1
            elif i_ltx_type == "Right Lung(1)":
                i_ltx_type = 2
            else:
                i_ltx_type = 0
            # Check images:
            folder_path = os.path.join(
                im_dir_dicom, str(row.patient_id), str(row[f"day_id_{day}"])
            )
            dicom_image_names = [
                x for x in os.listdir(folder_path) if x.endswith(".dcm")
            ]
            for im in dicom_image_names:
                # ds = pydicom.dcmread(os.path.join(folder_path, im))
                # desc = getattr(ds, 'SeriesDescription', 'Unknown')
                # patient_id | ltx_type | day | day_id | pao2_fio2 | xray | pgd | num_imgs
                a = [
                    row.patient_id,
                    i_ltx_type,
                    day,
                    int(row[f"day_id_{day}"]),
                    im,  # desc,
                    row[f"pao2_fio2_{day}"],
                    row[f"xray_{day}"],
                    row[f"pgd_{day}"],
                ]
                data.append(a)
    progress_callback(1, 1, "Loading")
    df_long = pd.DataFrame(
        data,
        columns=[
            "patient_id",
            "ltx_type",
            "day",
            "day_id",
            "im_name",  #'desc',
            "pao2_fio2",
            "xray",
            "pgd",
        ],
    )
    df2 = pd.read_excel("/media/Mostafa12TB/CXRs/PGD-paper-2024/Key_complete.xlsx")
    # merged_df = pd.merge(df_long, df2, on=["day_id", "patient_id"], how="inner")
    merged_df = pd.merge(df_long, df2, on=["patient_id", "day_id", 'day', 'im_name'], how="left")

    sorted_df = merged_df.sort_values(by=["patient_id", "day", "key"])
    lowest_key_per_day = (
        sorted_df.groupby(["patient_id", "day"]).first().reset_index()
    )
    lowest_key_per_day.patient_id.unique().shape
    df_long = lowest_key_per_day[
        [
            "patient_id",
            "ltx_type",
            "day",
            "day_id",
            "im_name",
            "pao2_fio2",
            "xray",
            "pgd",
        ]
    ]
    return df_long


## Train single lung stuff 
# Function to load all images from both directories
def load_dataset_single_lung(edema_dir, no_edema_dir):
    edema_images = glob.glob(os.path.join(edema_dir, '*.png'))
    no_edema_images = glob.glob(os.path.join(no_edema_dir, '*.png'))
    
    image_paths = edema_images + no_edema_images
    # Label 1 for edema images, 0 for no_edema images
    labels = [1] * len(edema_images) + [0] * len(no_edema_images)
    
    return image_paths, labels
    
def group_by_patient_single_lung(image_paths, labels):
    patient_dict = {}
    for path, label in zip(image_paths, labels):
        filename = os.path.basename(path)
        patient_id = filename.split("__")[0]
        if patient_id not in patient_dict:
            patient_dict[patient_id] = {"paths": [], "labels": []}
        patient_dict[patient_id]["paths"].append(path)
        patient_dict[patient_id]["labels"].append(label)
    return patient_dict

def train_test_split_by_patient_single_lung( patient_dict, test_ratio=0.2):
    patient_ids = np.array(list(patient_dict.keys()))
    np.random.shuffle(patient_ids)
    n_test = int(len(patient_ids) * test_ratio)
    test_ids = patient_ids[:n_test]
    train_ids = patient_ids[n_test:]

    train_paths, train_labels = [], []
    test_paths, test_labels = [], []

    for pid in train_ids:
        train_paths.extend(patient_dict[pid]["paths"])
        train_labels.extend(patient_dict[pid]["labels"])

    for pid in test_ids:
        test_paths.extend(patient_dict[pid]["paths"])
        test_labels.extend(patient_dict[pid]["labels"])

    return (train_paths, train_labels), (test_paths, test_labels)

class EdemaDataset_sigle_lung(Dataset):
    # The single lungs are already cropped and equalized.. just resize and maybe do augmentation
    def __init__(self, image_paths, labels, df, transforms=None, image_size=224, mode="train"):
        self.image_paths = image_paths
        self.labels = labels  # 1 for edema, 0 for no_edema
        self.transforms = transforms
        self.image_size = image_size
        self.mode = mode
        self.df = df

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        # Get Data
        filename = os.path.basename(img_path)
        patient_id, day_id, im_name, _ = filename.split("__")
        data_row = self.df[(self.df.patient_id == patient_id) & (self.df.day_id == int(day_id))]
        patient_id = data_row.iloc[0]["patient_id"]
        day_id     = data_row.iloc[0]["day_id"]
        xray_label = data_row.iloc[0]["xray"]
        pao2_fio2  = data_row.iloc[0]["pao2_fio2"]
        day        = data_row.iloc[0]["day"]


        # Get Image
        image = cv2.imread(img_path, 0)
        image = Image.fromarray(image)
        if self.mode == "train":
            if self.transforms is None:
                image = image_augmentation(image)
            else:
                image = self.transforms(image)
        
        image = np.array(image)
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        image = cv2.resize(
            image,
            dsize=(self.image_size, self.image_size),
            interpolation=cv2.INTER_LINEAR,
        )
        image = image / 255.0
        image = image.transpose((2, 0, 1)).astype(np.float32)
        label = torch.tensor(self.labels[idx], dtype=torch.float32)


        return (
            image,
            label,
            pao2_fio2,
            patient_id,
            day_id,
            day,
            img_path
        )    