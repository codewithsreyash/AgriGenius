# ==================================================
# CELL 0 [markdown]
# ==================================================
# MD: 
# MD: # AgriGenius
# MD: ## AI-Powered Plant Disease Detection and Smart Farming Assistant
# MD: 
# MD: ### 1. Project Introduction
# MD: 
# MD: Agriculture plays an important role in the economy and food
# MD: production. Plant diseases can significantly affect crop
# MD: quality and agricultural productivity.
# MD: 
# MD: Traditional plant disease identification often requires
# MD: manual observation and expert knowledge. This process
# MD: can be time-consuming and may lead to incorrect diagnosis.
# MD: 
# MD: AgriGenius is an AI-powered system designed to identify
# MD: plant diseases using images of plant leaves. It applies
# MD: image processing and machine learning techniques to
# MD: classify plant leaves into different disease categories.
# MD: 
# MD: The system aims to provide disease identification and
# MD: relevant smart farming guidance to assist users in
# MD: understanding plant health conditions.
# MD: 
# MD: ### 2. Problem Statement
# MD: 
# MD: To develop an AI-powered plant disease detection system
# MD: using image classification techniques that can identify
# MD: different plant diseases from leaf images and provide
# MD: relevant information to support agricultural decision-making.
# MD: 
# MD: ### 3. Project Objectives
# MD: 
# MD: 1. To collect and understand a suitable plant disease dataset.
# MD: 2. To perform descriptive statistical analysis.
# MD: 3. To explore and visualize the dataset.
# MD: 4. To preprocess plant leaf images.
# MD: 5. To extract useful features from images.
# MD: 6. To implement and compare suitable machine learning models.
# MD: 7. To evaluate model performance using appropriate metrics.
# MD: 8. To develop a working application for plant disease detection.
# MD: 
# MD: ### 4. Technologies Used
# MD: 
# MD: - Python
# MD: - Google Colab
# MD: - Pandas and NumPy
# MD: - OpenCV
# MD: - Matplotlib and Seaborn
# MD: - Scikit-learn
# MD: - TensorFlow and Keras
# MD: - Streamlit
# MD: 
# MD: ### 5. Expected Outcome
# MD: 
# MD: A working plant disease classification system capable
# MD: of predicting disease categories from plant leaf images
# MD: and providing relevant farming information.


# ==================================================
# CELL 1 [code]
# ==================================================


# ==================================================
# CELL 2 [markdown]
# ==================================================
# MD: 
# MD: ## 0. Development Environment Setup
# MD: 
# MD: ### Objective
# MD: The objective of this section is to configure the Python
# MD: environment required for the AgriGenius project.
# MD: 
# MD: ### Description
# MD: We will use Google Colab as our development environment.
# MD: It provides Python execution, access to computational
# MD: libraries and optional GPU acceleration.
# MD: 
# MD: The following libraries will be used:
# MD: 
# MD: - NumPy: Numerical computations.
# MD: - Pandas: Data manipulation and analysis.
# MD: - Matplotlib and Seaborn: Data visualization.
# MD: - OpenCV: Image processing.
# MD: - Scikit-learn: Machine learning and evaluation.
# MD: - TensorFlow: Deep learning model development.
# MD: 
# MD: We will also check the Python version, library versions
# MD: and GPU availability to ensure that the environment
# MD: is ready for further implementation.


# ==================================================
# CELL 3 [code]
# ==================================================

# ============================================
# AGRIGENIUS - ENVIRONMENT SETUP
# ============================================

# Import required libraries
import os
import sys
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
import sklearn
import tensorflow as tf

# Set random seeds for reproducibility
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Display project information
print("=" * 55)
print("AGRIGENIUS - AI-POWERED PLANT DISEASE DETECTION")
print("=" * 55)

# Python version
print("\nPython Version:", sys.version)

# Library versions
print("\nLIBRARY VERSIONS")
print("-" * 35)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("OpenCV:", cv2.__version__)
print("Scikit-learn:", sklearn.__version__)
print("TensorFlow:", tf.__version__)

# GPU availability
print("\nHARDWARE INFORMATION")
print("-" * 35)

gpu_devices = tf.config.list_physical_devices('GPU')

if gpu_devices:
    print("GPU Available!")
    for gpu in gpu_devices:
        print(gpu)
else:
    print("GPU Not Available - Using CPU")

# Visualization settings
plt.rcParams['figure.figsize'] = (8, 5)
sns.set_theme(style="whitegrid")

print("\nEnvironment setup completed successfully!")


# ==================================================
# CELL 4 [markdown]
# ==================================================
# MD: 
# MD: ## 1. Project Directory Structure
# MD: 
# MD: ### Objective
# MD: To create an organized directory structure for storing
# MD: the datasets, processed images, trained models and
# MD: project outputs.
# MD: 
# MD: ### Description
# MD: A structured project directory helps maintain the
# MD: different components of the machine learning workflow.
# MD: 
# MD: The following directories will be created:
# MD: 
# MD: 1. data/raw - Stores the original downloaded dataset.
# MD: 2. data/processed - Stores preprocessed data.
# MD: 3. models - Stores trained machine learning models.
# MD: 4. outputs/graphs - Stores visualization graphs.
# MD: 5. outputs/results - Stores evaluation results.
# MD: 6. outputs/reports - Stores generated reports.
# MD: 
# MD: This organization improves project management,
# MD: reproducibility and maintainability.


# ==================================================
# CELL 5 [code]
# ==================================================

# ============================================
# 1. PROJECT DIRECTORY STRUCTURE
# ============================================

import os

# Define the main project directory
PROJECT_DIR = "/content/AgriGenius"

# Define project subdirectories
directories = [
    "data/raw",
    "data/processed",
    "models",
    "outputs/graphs",
    "outputs/results",
    "outputs/reports"
]

# Create directories
for directory in directories:
    path = os.path.join(PROJECT_DIR, directory)
    os.makedirs(path, exist_ok=True)
    print("Created:", path)

# Display project structure
print("\nProject directory structure created successfully!")


# ==================================================
# CELL 6 [markdown]
# ==================================================
# MD: 
# MD: ## 2. Dataset Collection
# MD: 
# MD: ### 2.1 Dataset Source and Collection
# MD: 
# MD: The PlantVillage dataset is selected for the AgriGenius
# MD: project. It is a publicly available agricultural image
# MD: dataset hosted on Kaggle.
# MD: 
# MD: Dataset Identifier:
# MD: abdallahalidev/plantvillage-dataset
# MD: 
# MD: The dataset contains images of plant leaves belonging
# MD: to different crop and disease categories. These images
# MD: will be used to develop an image classification model.
# MD: 
# MD: The Color version of the dataset is selected because
# MD: RGB images preserve colour information that can be
# MD: useful for identifying visible symptoms of plant diseases.
# MD: 
# MD: ### Dataset Collection Method
# MD: 
# MD: The dataset will be downloaded directly from Kaggle
# MD: using the KaggleHub Python library.
# MD: 
# MD: After downloading, the dataset directory will be inspected
# MD: to identify the Color image collection and its class folders.
# MD: 
# MD: ### Expected Outcome
# MD: 
# MD: - Dataset downloaded successfully.
# MD: - Dataset directory identified.
# MD: - Color image collection located.
# MD: - Original dataset preserved in the raw data directory.


# ==================================================
# CELL 7 [code]
# ==================================================

# ============================================
# 2. DATASET COLLECTION
# ============================================

# Install KaggleHub
!pip -q install kagglehub

import os
import kagglehub

# Kaggle dataset identifier
DATASET_ID = "abdallahalidev/plantvillage-dataset"

# Download dataset
print("Downloading PlantVillage dataset...")

download_path = kagglehub.dataset_download(DATASET_ID)

print("\nDataset downloaded successfully!")
print("Original download location:", download_path)

# Define raw dataset location
RAW_DATA_DIR = "/content/AgriGenius/data/raw"

# Save the downloaded dataset path for reference
print("\nDataset download completed.")


# ==================================================
# CELL 8 [code]
# ==================================================

# ============================================
# 3. DATASET STRUCTURE SUMMARY
# ============================================

import os

# Find directories containing image classes
for root, dirs, files in os.walk(download_path):

    # Only display directories, not individual images
    dirs[:] = sorted(dirs)

    depth = root.replace(download_path, "").count(os.sep)

    if depth <= 3:
        print(f"\nFolder: {os.path.relpath(root, download_path)}")
        print("Subfolders:", len(dirs))
        print("Files:", len(files))

        if dirs:
            print("Folder names:", dirs[:15])


# ==================================================
# CELL 9 [code]
# ==================================================

# Count images in each Color dataset class

import os
import pandas as pd

DATASET_DIR = os.path.join(
    download_path,
    "plantvillage dataset",
    "color"
)

class_counts = []

for class_name in sorted(os.listdir(DATASET_DIR)):
    class_path = os.path.join(DATASET_DIR, class_name)

    if os.path.isdir(class_path):
        images = [
            f for f in os.listdir(class_path)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        class_counts.append({
            "Class": class_name,
            "Image_Count": len(images)
        })

class_distribution = pd.DataFrame(class_counts)

total_images = class_distribution["Image_Count"].sum()

print("Total Classes:", len(class_distribution))
print("Total Images:", total_images)

display(class_distribution)


# ==================================================
# CELL 10 [markdown]
# ==================================================
# MD: 
# MD: ### Dataset Distribution Analysis
# MD: 
# MD: The selected PlantVillage Color dataset contains 54,305
# MD: images distributed across 38 classes.
# MD: 
# MD: The number of images varies considerably between classes.
# MD: Orange___Haunglongbing_(Citrus_greening) has the highest
# MD: number of images (5,507), while Potato___healthy has
# MD: the lowest (152).
# MD: 
# MD: This indicates class imbalance in the dataset. Class
# MD: imbalance may affect model performance, so appropriate
# MD: evaluation metrics such as precision, recall and
# MD: macro F1-score will be considered.


# ==================================================
# CELL 11 [markdown]
# ==================================================
# MD: 
# MD: ### 2.5 Data Visualization – Class Distribution
# MD: 
# MD: Data visualization is the graphical representation of
# MD: dataset information.
# MD: 
# MD: A bar chart is used to compare the number of images
# MD: available in each plant disease category.
# MD: 
# MD: In this project, the class distribution chart helps us:
# MD: 1. Compare the number of images in all 38 classes.
# MD: 2. Identify classes with more or fewer images.
# MD: 3. Understand class imbalance.
# MD: 4. Plan suitable preprocessing and model evaluation.
# MD: 
# MD: The X-axis represents plant disease classes, while
# MD: the Y-axis represents the number of images.


# ==================================================
# CELL 12 [code]
# ==================================================

# ============================================
# 5. VISUALIZATION 1: CLASS DISTRIBUTION
# ============================================

import matplotlib.pyplot as plt
import os

plt.figure(figsize=(18, 8))

plt.bar(
    class_distribution["Class"],
    class_distribution["Image_Count"]
)

plt.title(
    "PlantVillage Color Dataset - Class Distribution",
    fontsize=16
)

plt.xlabel("Plant Disease Classes", fontsize=12)
plt.ylabel("Number of Images", fontsize=12)

plt.xticks(
    rotation=90,
    fontsize=8
)

plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()

# Save graph
graph_path = os.path.join(
    PROJECT_DIR,
    "outputs/graphs/class_distribution.png"
)

plt.savefig(graph_path, dpi=300, bbox_inches="tight")
plt.show()

print("Graph saved at:", graph_path)


# ==================================================
# CELL 13 [markdown]
# ==================================================
# MD: 
# MD: ### Observation – Class Distribution
# MD: 
# MD: The bar chart represents the distribution of 54,305
# MD: images across 38 plant disease classes.
# MD: 
# MD: Orange___Haunglongbing_(Citrus_greening) has the
# MD: highest number of images (5,507), followed by
# MD: Tomato___Tomato_Yellow_Leaf_Curl_Virus (5,357)
# MD: and Soybean___healthy (5,090).
# MD: 
# MD: Potato___healthy has the lowest number of images (152).
# MD: 
# MD: The visualization indicates that the dataset is
# MD: imbalanced because the number of images differs
# MD: significantly across classes.
# MD: 
# MD: Therefore, class imbalance must be considered during
# MD: model training and evaluation.


# ==================================================
# CELL 14 [markdown]
# ==================================================
# MD: 
# MD: ### 2.6 Visualization of Sample Plant Images
# MD: 
# MD: In this section, sample images are displayed from
# MD: different plant disease categories.
# MD: 
# MD: This visualization helps us understand:
# MD: 1. The appearance of healthy and diseased leaves.
# MD: 2. Differences in leaf colour and texture.
# MD: 3. The visual characteristics of different diseases.
# MD: 4. The type of image data used for classification.


# ==================================================
# CELL 15 [code]
# ==================================================

# ============================================
# VISUALIZATION 2: SAMPLE PLANT LEAF IMAGES
# ============================================

import os
import random
import matplotlib.pyplot as plt
import cv2

# Select six classes for visual inspection
selected_classes = [
    "Apple___Apple_scab",
    "Apple___healthy",
    "Corn_(maize)___Common_rust_",
    "Grape___Black_rot",
    "Potato___Early_blight",
    "Tomato___healthy"
]

plt.figure(figsize=(15, 9))

for index, class_name in enumerate(selected_classes):

    class_path = os.path.join(DATASET_DIR, class_name)

    image_files = [
        file for file in os.listdir(class_path)
        if file.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    # Select one random image
    image_name = random.choice(image_files)
    image_path = os.path.join(class_path, image_name)

    # Read image and convert BGR to RGB
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    plt.subplot(2, 3, index + 1)
    plt.imshow(image)
    plt.title(class_name.replace("___", "\n"))
    plt.axis("off")

plt.suptitle("Sample Images from PlantVillage Color Dataset",
             fontsize=16)

plt.tight_layout()
plt.show()


# ==================================================
# CELL 16 [markdown]
# ==================================================
# MD: 
# MD: ### Observation – Sample Plant Images
# MD: 
# MD: Six sample images from different plant disease classes
# MD: were visualized.
# MD: 
# MD: The images show differences in leaf colour, texture,
# MD: shape and visible disease symptoms.
# MD: 
# MD: Diseased leaves contain visible spots, lesions or
# MD: discoloration, whereas healthy leaves generally show
# MD: normal green colour and appearance.
# MD: 
# MD: These visual characteristics demonstrate why image
# MD: classification can be used for plant disease detection.


# ==================================================
# CELL 17 [markdown]
# ==================================================
# MD: 
# MD: ### 2.7 Image Dimensions Analysis
# MD: 
# MD: Images may have different widths and heights.
# MD: 
# MD: Before training a machine learning or deep learning
# MD: model, images generally need a consistent input size.
# MD: 
# MD: In this section, we inspect the dimensions and colour
# MD: channels of sample images.
# MD: 
# MD: The analysis helps determine whether image resizing
# MD: and format conversion are required during preprocessing.


# ==================================================
# CELL 18 [code]
# ==================================================

# ============================================
# VISUALIZATION 3: IMAGE DIMENSIONS
# ============================================

import os
import cv2
import pandas as pd
import matplotlib.pyplot as plt

image_records = []

# Inspect a maximum of 10 images from each class
for class_name in sorted(os.listdir(DATASET_DIR)):

    class_path = os.path.join(DATASET_DIR, class_name)

    if not os.path.isdir(class_path):
        continue

    image_files = [
        f for f in os.listdir(class_path)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    for image_name in image_files[:10]:

        image_path = os.path.join(class_path, image_name)
        image = cv2.imread(image_path)

        if image is not None:
            height, width, channels = image.shape

            image_records.append({
                "Class": class_name,
                "Image": image_name,
                "Width": width,
                "Height": height,
                "Channels": channels
            })

# Create DataFrame
image_dimensions = pd.DataFrame(image_records)

print("Number of images inspected:", len(image_dimensions))

print("\nImage dimension statistics:")
display(image_dimensions[["Width", "Height", "Channels"]].describe())

# Visualize image dimensions
plt.figure(figsize=(10, 5))

plt.scatter(
    image_dimensions["Width"],
    image_dimensions["Height"],
    alpha=0.6
)

plt.title("Distribution of Image Dimensions")
plt.xlabel("Image Width (pixels)")
plt.ylabel("Image Height (pixels)")
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()


# ==================================================
# CELL 19 [markdown]
# ==================================================
# MD: 
# MD: ### Observation – Image Dimensions
# MD: 
# MD: A sample of 380 images (10 from each of the 38
# MD: classes) was inspected.
# MD: 
# MD: The analysis showed that all inspected images have
# MD: a width of 256 pixels, a height of 256 pixels and
# MD: three colour channels.
# MD: 
# MD: The standard deviation of width and height is zero,
# MD: indicating consistent image dimensions in the sample.
# MD: 
# MD: Therefore, the dataset already has a consistent
# MD: image size in the inspected sample. This can simplify
# MD: the image preprocessing process.


# ==================================================
# CELL 20 [markdown]
# ==================================================
# MD: 
# MD: ### 2.8 RGB Pixel Intensity Distribution
# MD: 
# MD: An RGB image consists of three colour channels:
# MD: Red, Green and Blue.
# MD: 
# MD: Each pixel channel contains an intensity value
# MD: ranging from 0 to 255.
# MD: 
# MD: A histogram represents the frequency of different
# MD: pixel intensity values.
# MD: 
# MD: This analysis helps us understand the colour and
# MD: brightness characteristics of plant leaf images.


# ==================================================
# CELL 21 [code]
# ==================================================

# ============================================
# VISUALIZATION 4: RGB PIXEL INTENSITY
# ============================================

import cv2
import os
import matplotlib.pyplot as plt

# Select one sample image
sample_class = "Apple___Apple_scab"
sample_folder = os.path.join(DATASET_DIR, sample_class)

sample_files = [
    f for f in os.listdir(sample_folder)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

sample_path = os.path.join(sample_folder, sample_files[0])

# Read image and convert BGR to RGB
sample_image = cv2.imread(sample_path)
sample_image = cv2.cvtColor(sample_image, cv2.COLOR_BGR2RGB)

# Display image and RGB histograms
plt.figure(figsize=(14, 5))

plt.subplot(1, 2, 1)
plt.imshow(sample_image)
plt.title("Sample Apple Scab Image")
plt.axis("off")

plt.subplot(1, 2, 2)

channel_names = ["Red", "Green", "Blue"]

for channel, name in enumerate(channel_names):
    histogram = cv2.calcHist(
        [sample_image],
        [channel],
        None,
        [256],
        [0, 256]
    )

    plt.plot(histogram, label=name)

plt.title("RGB Pixel Intensity Histogram")
plt.xlabel("Pixel Intensity (0–255)")
plt.ylabel("Frequency")
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()


# ==================================================
# CELL 22 [markdown]
# ==================================================
# MD: 
# MD: ### Observation – RGB Pixel Intensity Distribution
# MD: 
# MD: The RGB histogram of a sample Apple Scab image
# MD: was plotted to examine its colour intensity distribution.
# MD: 
# MD: The histogram shows the frequency of pixel values
# MD: ranging from 0 to 255 across Red, Green and Blue
# MD: channels.
# MD: 
# MD: Each channel has a different intensity distribution.
# MD: The green channel shows prominent peaks due to the
# MD: green leaf regions, while the other channels also
# MD: contain contributions from the leaf and background.
# MD: 
# MD: This demonstrates that RGB colour information can
# MD: provide useful visual features for plant disease
# MD: classification.


# ==================================================
# CELL 23 [markdown]
# ==================================================
# MD: 
# MD: ## 3. Data Preparation and Preprocessing
# MD: 
# MD: Data preprocessing is the process of preparing raw
# MD: data before using it to train a machine learning model.
# MD: 
# MD: It improves data quality and helps ensure that the
# MD: model receives valid and consistent input.
# MD: 
# MD: ### 3.1 Checking for Corrupted Images
# MD: 
# MD: An image may be corrupted or unreadable due to
# MD: incomplete downloads or invalid file contents.
# MD: 
# MD: In this step, OpenCV is used to read images and
# MD: identify files that cannot be opened.
# MD: 
# MD: Unreadable images will be recorded for further
# MD: inspection.


# ==================================================
# CELL 24 [code]
# ==================================================

# ============================================
# 3.1 CHECKING FOR CORRUPTED IMAGES
# ============================================

import os
import cv2

corrupted_images = []
valid_images = 0

# Check images in all 38 Color classes
for class_name in sorted(os.listdir(DATASET_DIR)):

    class_path = os.path.join(DATASET_DIR, class_name)

    if not os.path.isdir(class_path):
        continue

    for image_name in os.listdir(class_path):

        if image_name.lower().endswith(
            (".jpg", ".jpeg", ".png")
        ):

            image_path = os.path.join(class_path, image_name)

            image = cv2.imread(image_path)

            if image is None:
                corrupted_images.append(image_path)
            else:
                valid_images += 1

print("IMAGE VALIDATION RESULTS")
print("=" * 40)

print("Total images checked:", valid_images + len(corrupted_images))
print("Valid images:", valid_images)
print("Corrupted images:", len(corrupted_images))

if len(corrupted_images) == 0:
    print("\nAll images were read successfully.")
else:
    print("\nCorrupted image paths:")
    for path in corrupted_images[:10]:
        print(path)


# ==================================================
# CELL 25 [markdown]
# ==================================================
# MD: 
# MD: ### Observation – Corrupted Image Detection
# MD: 
# MD: All 54,305 images in the PlantVillage Color dataset
# MD: were checked using OpenCV.
# MD: 
# MD: All 54,305 images were successfully read, and no
# MD: corrupted or unreadable images were detected.
# MD: 
# MD: Therefore, no images needed to be removed due to
# MD: image-reading errors.
# MD: 
# MD: This validation confirms that all dataset images
# MD: passed the image decoding check.


# ==================================================
# CELL 26 [markdown]
# ==================================================
# MD: 
# MD: ### 3.2 Label Encoding
# MD: 
# MD: Label encoding is a preprocessing technique used
# MD: to convert categorical class labels into numerical
# MD: values.
# MD: 
# MD: Machine learning algorithms generally require
# MD: numerical labels instead of text labels.
# MD: 
# MD: In this project, each plant disease category is
# MD: assigned a unique integer from 0 to 37.
# MD: 
# MD: The encoded labels will be used as target values
# MD: during model training.


# ==================================================
# CELL 27 [code]
# ==================================================

# ============================================
# 3.2 LABEL ENCODING
# ============================================

from sklearn.preprocessing import LabelEncoder

# Get all class names
class_names = sorted([
    folder for folder in os.listdir(DATASET_DIR)
    if os.path.isdir(os.path.join(DATASET_DIR, folder))
])

# Create and fit label encoder
label_encoder = LabelEncoder()
label_encoder.fit(class_names)

# Display class-to-number mapping
label_mapping = pd.DataFrame({
    "Class_Name": label_encoder.classes_,
    "Encoded_Label": range(len(label_encoder.classes_))
})

print("Total encoded classes:", len(label_encoder.classes_))
display(label_mapping)

# Save mapping
mapping_path = os.path.join(
    PROJECT_DIR,
    "outputs/results/label_mapping.csv"
)

label_mapping.to_csv(mapping_path, index=False)

print("Label mapping saved at:", mapping_path)


# ==================================================
# CELL 28 [markdown]
# ==================================================
# MD: 
# MD: ### Observation – Label Encoding
# MD: 
# MD: Label encoding was successfully applied to all
# MD: 38 plant disease and healthy categories.
# MD: 
# MD: Each category was assigned a unique integer label
# MD: ranging from 0 to 37.
# MD: 
# MD: The mapping was saved as a CSV file for future use
# MD: during model training and prediction.
# MD: 
# MD: This converts categorical target labels into a
# MD: numerical format suitable for classification.


# ==================================================
# CELL 29 [markdown]
# ==================================================
# MD: 
# MD: ### 3.3 Image Normalization
# MD: 
# MD: Image normalization is a preprocessing technique
# MD: used to scale pixel intensity values into a common
# MD: range.
# MD: 
# MD: In RGB images, pixel values normally range from
# MD: 0 to 255.
# MD: 
# MD: In this project, pixel values are divided by 255
# MD: to convert them into the range 0 to 1.
# MD: 
# MD: Normalization helps provide consistent numerical
# MD: input to machine learning and deep learning models.


# ==================================================
# CELL 30 [code]
# ==================================================

# ============================================
# 3.3 IMAGE NORMALIZATION
# ============================================

import cv2
import os
import numpy as np
import matplotlib.pyplot as plt

# Select one sample image
sample_class = "Apple___Apple_scab"
sample_folder = os.path.join(DATASET_DIR, sample_class)

sample_image_name = os.listdir(sample_folder)[0]
sample_image_path = os.path.join(
    sample_folder,
    sample_image_name
)

# Read image and convert BGR to RGB
original_image = cv2.imread(sample_image_path)
original_image = cv2.cvtColor(
    original_image,
    cv2.COLOR_BGR2RGB
)

# Normalize pixel values
normalized_image = original_image.astype("float32") / 255.0

# Display pixel ranges
print("Original pixel range:",
      original_image.min(), "to", original_image.max())

print("Normalized pixel range:",
      normalized_image.min(), "to", normalized_image.max())

# Display original and normalized images
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.imshow(original_image)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(normalized_image)
plt.title("Normalized Image")
plt.axis("off")

plt.tight_layout()
plt.show()


# ==================================================
# CELL 31 [markdown]
# ==================================================
# MD: 
# MD: ### Observation – Image Normalization
# MD: 
# MD: Image normalization was performed by dividing the
# MD: original pixel values by 255.
# MD: 
# MD: The original pixel range of 0 to 255 was successfully
# MD: converted into a normalized range of 0 to 1.
# MD: 
# MD: The original and normalized images have similar
# MD: visual appearances, but their numerical pixel values
# MD: are represented on different scales.
# MD: 
# MD: Normalization prepares image data for consistent
# MD: model input during training.


# ==================================================
# CELL 32 [markdown]
# ==================================================
# MD: 
# MD: ### 3.4 Dataset Splitting
# MD: 
# MD: Dataset splitting divides the available data into
# MD: separate subsets for model development and evaluation.
# MD: 
# MD: In this project, the dataset is divided into three parts:
# MD: 
# MD: 1. Training set (70%): Used to train the model.
# MD: 2. Validation set (15%): Used to tune model parameters
# MD:    and monitor performance.
# MD: 3. Testing set (15%): Used for final evaluation on
# MD:    unseen images.
# MD: 
# MD: Stratified splitting is used to maintain approximately
# MD: the same class distribution in all three subsets.
# MD: 
# MD: A fixed random state is used to make the split
# MD: reproducible.


# ==================================================
# CELL 33 [code]
# ==================================================

# ============================================
# 3.4 STRATIFIED DATASET SPLITTING
# ============================================

import os
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42

# Create image paths and corresponding labels
image_paths = []
image_labels = []

for class_name in class_names:

    class_path = os.path.join(DATASET_DIR, class_name)

    for image_name in os.listdir(class_path):

        if image_name.lower().endswith(
            (".jpg", ".jpeg", ".png")
        ):
            image_paths.append(
                os.path.join(class_path, image_name)
            )

            image_labels.append(
                label_encoder.transform([class_name])[0]
            )

# Create dataset DataFrame
dataset_df = pd.DataFrame({
    "Image_Path": image_paths,
    "Label": image_labels
})

# First split: 70% training, 30% temporary
train_df, temp_df = train_test_split(
    dataset_df,
    test_size=0.30,
    random_state=SEED,
    stratify=dataset_df["Label"]
)

# Second split: 15% validation, 15% testing
validation_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=SEED,
    stratify=temp_df["Label"]
)

# Reset indexes
train_df = train_df.reset_index(drop=True)
validation_df = validation_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

# Display split summary
print("DATASET SPLIT SUMMARY")
print("=" * 45)

print("Total images:", len(dataset_df))
print("Training images:", len(train_df))
print("Validation images:", len(validation_df))
print("Testing images:", len(test_df))

print("\nTraining percentage:",
      round(len(train_df) / len(dataset_df) * 100, 2), "%")

print("Validation percentage:",
      round(len(validation_df) / len(dataset_df) * 100, 2), "%")

print("Testing percentage:",
      round(len(test_df) / len(dataset_df) * 100, 2), "%")

# Save split information
train_df.to_csv(
    os.path.join(PROJECT_DIR, "data/processed/train.csv"),
    index=False
)

validation_df.to_csv(
    os.path.join(PROJECT_DIR, "data/processed/validation.csv"),
    index=False
)

test_df.to_csv(
    os.path.join(PROJECT_DIR, "data/processed/test.csv"),
    index=False
)

print("\nDataset split files saved successfully.")


# ==================================================
# CELL 34 [markdown]
# ==================================================
# MD: 
# MD: ### Observation – Dataset Splitting
# MD: 
# MD: The dataset containing 54,305 images was divided
# MD: using stratified sampling with a 70:15:15 ratio.
# MD: 
# MD: The training set contains 38,013 images (70%),
# MD: the validation set contains 8,146 images (15%),
# MD: and the testing set contains 8,146 images (15%).
# MD: 
# MD: Stratified splitting helps maintain the representation
# MD: of all 38 classes across the three subsets.
# MD: 
# MD: The split datasets were saved as CSV files for
# MD: future model training and evaluation.


# ==================================================
# CELL 35 [markdown]
# ==================================================
# MD: 
# MD: ### 3.5 Class Distribution Verification
# MD: 
# MD: After splitting the dataset, class distribution is
# MD: checked in the training, validation and testing sets.
# MD: 
# MD: This ensures that all classes are represented in
# MD: each subset and that stratified sampling has
# MD: maintained a balanced proportion of class labels.


# ==================================================
# CELL 36 [code]
# ==================================================

# ============================================
# 3.5 VERIFY CLASS DISTRIBUTION AFTER SPLITTING
# ============================================

# Count images per class in each subset
train_counts = train_df["Label"].value_counts().sort_index()
val_counts = validation_df["Label"].value_counts().sort_index()
test_counts = test_df["Label"].value_counts().sort_index()

# Combine results
split_distribution = pd.DataFrame({
    "Class": label_encoder.classes_,
    "Training": train_counts.reindex(range(38)).values,
    "Validation": val_counts.reindex(range(38)).values,
    "Testing": test_counts.reindex(range(38)).values
})

print("CLASS DISTRIBUTION ACROSS DATASET SPLITS")
display(split_distribution)

# Verify class coverage
print("\nNumber of classes in each subset:")
print("Training:", train_df["Label"].nunique())
print("Validation:", validation_df["Label"].nunique())
print("Testing:", test_df["Label"].nunique())

# Save verification results
split_distribution.to_csv(
    os.path.join(
        PROJECT_DIR,
        "outputs/results/split_class_distribution.csv"
    ),
    index=False
)


# ==================================================
# CELL 37 [markdown]
# ==================================================
# MD: 
# MD: ### Observation – Class Distribution Verification
# MD: 
# MD: The class distribution was verified after splitting
# MD: the dataset.
# MD: 
# MD: All 38 classes are present in the training,
# MD: validation and testing subsets.
# MD: 
# MD: The number of images in each class is distributed
# MD: approximately according to the 70:15:15 ratio.
# MD: 
# MD: This confirms that stratified sampling maintained
# MD: class representation across all three subsets.


# ==================================================
# CELL 38 [markdown]
# ==================================================
# MD: 
# MD: ## 4. Feature Extraction
# MD: 
# MD: Feature extraction is the process of converting raw
# MD: images into meaningful numerical representations.
# MD: 
# MD: These numerical features help machine learning
# MD: algorithms identify patterns and differences between
# MD: plant disease categories.
# MD: 
# MD: In this project, colour histogram and texture features
# MD: will be extracted from plant leaf images.
# MD: 
# MD: ### 4.1 Colour Feature Extraction
# MD: 
# MD: Colour features describe the distribution of colours
# MD: in an image.
# MD: 
# MD: RGB colour histograms are used to calculate the
# MD: frequency of different intensity values in the
# MD: Red, Green and Blue channels.


# ==================================================
# CELL 39 [code]
# ==================================================

# ============================================
# 4.1 COLOUR FEATURE EXTRACTION
# ============================================

import cv2
import numpy as np
import os
import matplotlib.pyplot as plt

# Select one sample image
sample_class = "Apple___Apple_scab"

sample_folder = os.path.join(
    DATASET_DIR,
    sample_class
)

sample_image_name = os.listdir(sample_folder)[0]

sample_image_path = os.path.join(
    sample_folder,
    sample_image_name
)

# Read image in RGB format
image = cv2.imread(sample_image_path)
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Extract histogram for each RGB channel
color_features = []

for channel in range(3):

    histogram = cv2.calcHist(
        [image],
        [channel],
        None,
        [8],
        [0, 256]
    )

    # Normalize histogram
    histogram = cv2.normalize(
        histogram,
        histogram
    )

    color_features.extend(histogram.flatten())

# Convert features into NumPy array
color_features = np.array(color_features)

print("Extracted colour features:")
print(color_features)

print("\nTotal colour features:", len(color_features))


# ==================================================
# CELL 40 [markdown]
# ==================================================
# MD: 
# MD: ### Observation – Colour Feature Extraction
# MD: 
# MD: Colour histogram features were extracted from a
# MD: sample Apple Scab image using OpenCV.
# MD: 
# MD: Eight histogram bins were calculated for each of
# MD: the three RGB channels.
# MD: 
# MD: Therefore, a total of 24 numerical colour features
# MD: were generated.
# MD: 
# MD: These features represent the distribution of pixel
# MD: intensities and can be used as input to machine
# MD: learning classification algorithms.


# ==================================================
# CELL 41 [markdown]
# ==================================================
# MD: 
# MD: ### 4.2 Texture Feature Extraction using GLCM
# MD: 
# MD: Texture features describe the spatial arrangement
# MD: of pixel intensities in an image.
# MD: 
# MD: Gray-Level Co-occurrence Matrix (GLCM) is a
# MD: statistical method used to analyze texture patterns.
# MD: 
# MD: It measures how frequently pairs of pixel intensity
# MD: values occur next to each other at a specified
# MD: distance and direction.
# MD: 
# MD: In this project, the following GLCM features will
# MD: be extracted:
# MD: 
# MD: 1. Contrast – Measures local intensity variation.
# MD: 2. Dissimilarity – Measures differences between
# MD:    neighbouring pixel values.
# MD: 3. Homogeneity – Measures similarity of neighbouring
# MD:    pixel values.
# MD: 4. Energy – Measures textural uniformity.
# MD: 5. Correlation – Measures the relationship between
# MD:    neighbouring pixel values.


# ==================================================
# CELL 42 [code]
# ==================================================

# ============================================
# 4.2 TEXTURE FEATURE EXTRACTION USING GLCM
# ============================================

from skimage.feature import graycomatrix, graycoprops

# Convert RGB image to grayscale
gray_image = cv2.cvtColor(
    image,
    cv2.COLOR_RGB2GRAY
)

# Reduce intensity levels to 32
gray_image = (gray_image / 8).astype(np.uint8)

# Calculate Gray-Level Co-occurrence Matrix
glcm = graycomatrix(
    gray_image,
    distances=[1],
    angles=[0],
    levels=32,
    symmetric=True,
    normed=True
)

# Extract texture properties
texture_features = {
    "Contrast": graycoprops(glcm, "contrast")[0, 0],
    "Dissimilarity": graycoprops(glcm, "dissimilarity")[0, 0],
    "Homogeneity": graycoprops(glcm, "homogeneity")[0, 0],
    "Energy": graycoprops(glcm, "energy")[0, 0],
    "Correlation": graycoprops(glcm, "correlation")[0, 0]
}

print("Extracted texture features:")
for feature, value in texture_features.items():
    print(f"{feature}: {value:.6f}")

print("\nTotal texture features:", len(texture_features))


# ==================================================
# CELL 43 [markdown]
# ==================================================
# MD: 
# MD: ### Observation – Texture Feature Extraction
# MD: 
# MD: GLCM was used to extract five texture features
# MD: from a sample Apple Scab image.
# MD: 
# MD: The extracted features were Contrast, Dissimilarity,
# MD: Homogeneity, Energy and Correlation.
# MD: 
# MD: These features describe the intensity variations
# MD: and spatial texture patterns of the leaf image.


# ==================================================
# CELL 44 [markdown]
# ==================================================
# MD: 
# MD: ### 4.3 Feature Combination
# MD: 
# MD: The colour and texture features are combined
# MD: to create a single feature vector.
# MD: 
# MD: The combined feature vector contains 29 numerical
# MD: features for each image:
# MD: 
# MD: - 24 colour histogram features
# MD: - 5 GLCM texture features
# MD: 
# MD: This combined representation is used for
# MD: machine learning classification.


# ==================================================
# CELL 45 [code]
# ==================================================

# ============================================
# 4.3 COMBINE COLOUR AND TEXTURE FEATURES
# ============================================

# Convert texture dictionary values into an array
texture_array = np.array(
    list(texture_features.values())
)

# Combine colour and texture features
combined_features = np.concatenate(
    (color_features, texture_array)
)

print("Combined feature vector:")
print(combined_features)

print("\nColour features:", len(color_features))
print("Texture features:", len(texture_array))
print("Total combined features:", len(combined_features))
print("Feature vector shape:", combined_features.shape)


# ==================================================
# CELL 46 [markdown]
# ==================================================
# MD: 
# MD: ## 5. Feature Extraction from the Complete Dataset
# MD: 
# MD: The same colour histogram and GLCM feature
# MD: extraction techniques are applied to all images.
# MD: 
# MD: Each image is represented using 29 numerical
# MD: features.
# MD: 
# MD: The extracted features and corresponding class
# MD: labels are stored for training, validation and
# MD: testing machine learning models.


# ==================================================
# CELL 47 [markdown]
# ==================================================
# MD: 
# MD: ### 5.1 Creating the Feature Extraction Function
# MD: 
# MD: A reusable function is created to extract 29
# MD: features from an image.
# MD: 
# MD: It performs the following operations:
# MD: 
# MD: 1. Reads the image.
# MD: 2. Extracts 24 RGB colour histogram features.
# MD: 3. Converts the image into grayscale.
# MD: 4. Calculates the GLCM matrix.
# MD: 5. Extracts 5 texture features.
# MD: 6. Combines both feature sets into one vector.
# MD: 
# MD: The function returns 29 numerical features.


# ==================================================
# CELL 48 [code]
# ==================================================

# ============================================
# 5.1 FEATURE EXTRACTION FUNCTION
# ============================================

from skimage.feature import graycomatrix, graycoprops

def extract_features(image_path):

    # Read image
    img = cv2.imread(image_path)

    if img is None:
        return None

    # Convert BGR to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Extract RGB colour histogram
    color_features = []

    for channel in range(3):

        histogram = cv2.calcHist(
            [img],
            [channel],
            None,
            [8],
            [0, 256]
        )

        histogram = cv2.normalize(histogram, histogram)

        color_features.extend(histogram.flatten())

    # Convert image to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # Reduce intensity levels
    gray = (gray / 8).astype(np.uint8)

    # Calculate GLCM
    glcm = graycomatrix(
        gray,
        distances=[1],
        angles=[0],
        levels=32,
        symmetric=True,
        normed=True
    )

    # Extract texture features
    texture_features = [
        graycoprops(glcm, "contrast")[0, 0],
        graycoprops(glcm, "dissimilarity")[0, 0],
        graycoprops(glcm, "homogeneity")[0, 0],
        graycoprops(glcm, "energy")[0, 0],
        graycoprops(glcm, "correlation")[0, 0]
    ]

    # Combine colour and texture features
    combined = np.concatenate([
        np.array(color_features),
        np.array(texture_features)
    ])

    return combined


print("Feature extraction function created successfully!")


# ==================================================
# CELL 49 [markdown]
# ==================================================
# MD: 
# MD: ### 5.2 Testing the Feature Extraction Function
# MD: 
# MD: The feature extraction function is tested on
# MD: one sample image to verify that it returns
# MD: exactly 29 numerical features.
# MD: 
# MD: This ensures that the function works correctly
# MD: before applying it to the complete dataset.


# ==================================================
# CELL 50 [code]
# ==================================================

# ============================================
# 5.2 TEST FEATURE EXTRACTION
# ============================================

test_features = extract_features(sample_image_path)

print("Feature extraction test completed.")

print("Feature vector:", test_features)

print("Feature vector shape:", test_features.shape)

print("Total features:", len(test_features))


# ==================================================
# CELL 51 [markdown]
# ==================================================
# MD: 
# MD: ### 5.3 Extracting Features from All Dataset Images
# MD: 
# MD: The feature extraction function is applied to
# MD: all images in the training, validation and
# MD: testing datasets.
# MD: 
# MD: Each image generates 29 numerical features.
# MD: 
# MD: The extracted features and class labels are
# MD: stored separately for each dataset.
# MD: 
# MD: Progress is displayed during processing.


# ==================================================
# CELL 52 [code]
# ==================================================

# ============================================
# 5.3 EXTRACT FEATURES FROM ALL DATASETS
# ============================================

from tqdm.notebook import tqdm

def process_dataset(dataframe, dataset_name):

    features = []
    labels = []

    print(f"\nProcessing {dataset_name} dataset...")
    print("Total images:", len(dataframe))

    for _, row in tqdm(
        dataframe.iterrows(),
        total=len(dataframe),
        desc=dataset_name
    ):

        extracted = extract_features(row["Image_Path"])

        if extracted is not None:
            features.append(extracted)
            labels.append(row["Label"])

    X = np.array(features, dtype=np.float32)
    y = np.array(labels)

    print(f"\n{dataset_name} completed!")
    print("Feature shape:", X.shape)
    print("Label shape:", y.shape)

    return X, y


# Extract training features
X_train, y_train = process_dataset(
    train_df, "Training"
)

# Extract validation features
X_val, y_val = process_dataset(
    validation_df, "Validation"
)

# Extract testing features
X_test, y_test = process_dataset(
    test_df, "Testing"
)

print("\nAll feature extraction completed!")


# ==================================================
# CELL 53 [markdown]
# ==================================================
# MD: 
# MD: ### 5.4 Saving Extracted Features
# MD: 
# MD: The extracted training, validation and testing
# MD: features are saved in compressed NumPy files.
# MD: 
# MD: This avoids repeating the time-consuming feature
# MD: extraction process.
# MD: 
# MD: The saved files contain:
# MD: - X_train and y_train
# MD: - X_val and y_val
# MD: - X_test and y_test


# ==================================================
# CELL 54 [code]
# ==================================================

# ============================================
# 5.4 SAVE EXTRACTED FEATURES
# ============================================

FEATURE_DIR = "/content/AgriGenius/data/processed"

# Save all feature arrays
np.savez_compressed(
    os.path.join(FEATURE_DIR, "extracted_features.npz"),
    X_train=X_train,
    y_train=y_train,
    X_val=X_val,
    y_val=y_val,
    X_test=X_test,
    y_test=y_test
)

print("Feature data saved successfully!")

print("\nSaved file:")
print(os.path.join(FEATURE_DIR, "extracted_features.npz"))

# Verify saved file
saved_data = np.load(
    os.path.join(FEATURE_DIR, "extracted_features.npz")
)

print("\nVerification:")
for key in saved_data.files:
    print(key, ":", saved_data[key].shape)


# ==================================================
# CELL 55 [markdown]
# ==================================================
# MD: 
# MD: ## 6. Machine Learning Model Implementation
# MD: 
# MD: Machine learning classification algorithms are
# MD: used to identify plant diseases using the extracted
# MD: colour and texture features.
# MD: 
# MD: The following algorithms are implemented:
# MD: 
# MD: 1. Decision Tree Classifier
# MD: 2. Random Forest Classifier
# MD: 
# MD: The models are trained using training data and
# MD: compared using validation data.
# MD: 
# MD: ### 6.1 Decision Tree Classifier
# MD: 
# MD: Decision Tree is a supervised machine learning
# MD: algorithm used for classification.
# MD: 
# MD: It creates a tree-like structure by dividing data
# MD: based on feature values.
# MD: 
# MD: Each internal node represents a decision,
# MD: each branch represents an outcome, and each
# MD: leaf node represents a predicted class.
# MD: 
# MD: In this project, the Decision Tree predicts one
# MD: of the 38 plant disease classes using 29 features.


# ==================================================
# CELL 56 [code]
# ==================================================

# ============================================
# 6.1 DECISION TREE CLASSIFIER
# ============================================

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Create Decision Tree model
dt_model = DecisionTreeClassifier(
    random_state=42,
    class_weight="balanced"
)

# Train the model
dt_model.fit(X_train, y_train)

print("Decision Tree training completed!")

# Predict validation data
dt_predictions = dt_model.predict(X_val)

# Calculate validation accuracy
dt_accuracy = accuracy_score(
    y_val,
    dt_predictions
)

print("\nDecision Tree Validation Accuracy:",
      round(dt_accuracy * 100, 2), "%")


# ==================================================
# CELL 57 [markdown]
# ==================================================
# MD: 
# MD: ### Observation – Decision Tree Classifier
# MD: 
# MD: The Decision Tree classifier was trained using
# MD: 38,013 training images and evaluated on
# MD: 8,146 validation images.
# MD: 
# MD: The model achieved a validation accuracy of
# MD: 61.06%.
# MD: 
# MD: This model provides a baseline for comparing
# MD: the performance of other classification algorithms.
# MD: 


# ==================================================
# CELL 58 [markdown]
# ==================================================
# MD: 
# MD: ### 6.2 Random Forest Classifier
# MD: 
# MD: Random Forest is a supervised ensemble learning
# MD: algorithm used for classification and regression.
# MD: 
# MD: It creates multiple decision trees and combines
# MD: their predictions to produce the final result.
# MD: 
# MD: For classification, the final prediction is generally
# MD: determined through majority voting.
# MD: 
# MD: In this project, Random Forest is used to classify
# MD: plant diseases into 38 categories using 29 extracted
# MD: features.


# ==================================================
# CELL 59 [code]
# ==================================================

# ============================================
# 6.2 RANDOM FOREST CLASSIFIER
# ============================================

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Create Random Forest model
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced_subsample",
    n_jobs=-1
)

# Train the model
rf_model.fit(X_train, y_train)

print("Random Forest training completed!")

# Predict validation data
rf_predictions = rf_model.predict(X_val)

# Calculate validation accuracy
rf_accuracy = accuracy_score(
    y_val,
    rf_predictions
)

print("\nRandom Forest Validation Accuracy:",
      round(rf_accuracy * 100, 2), "%")



# ==================================================
# CELL 60 [markdown]
# ==================================================
# MD: 
# MD: ### Observation – Random Forest Classifier
# MD: 
# MD: The Random Forest classifier was trained using
# MD: 38,013 training images and evaluated on
# MD: 8,146 validation images.
# MD: 
# MD: It achieved a validation accuracy of 80.70%.
# MD: 
# MD: Random Forest performed better than Decision Tree
# MD: by 19.64 percentage points.
# MD: 
# MD: This indicates that combining multiple decision
# MD: trees improved classification performance.


# ==================================================
# CELL 61 [markdown]
# ==================================================
# MD: 
# MD: ### 6.3 Model Evaluation Metrics
# MD: 
# MD: The trained models are evaluated using
# MD: precision, recall and F1-score.
# MD: 
# MD: Precision measures the correctness of positive
# MD: predictions.
# MD: 
# MD: Recall measures how many actual class samples
# MD: are correctly identified.
# MD: 
# MD: F1-score is the harmonic mean of precision
# MD: and recall.
# MD: 
# MD: Macro average calculates the metric independently
# MD: for each class and gives equal importance to all
# MD: 38 classes.


# ==================================================
# CELL 62 [code]
# ==================================================

# ============================================
# 6.3 DETAILED MODEL EVALUATION
# ============================================

from sklearn.metrics import classification_report

# Decision Tree evaluation
print("DECISION TREE CLASSIFICATION REPORT")

print(classification_report(
    y_val,
    dt_predictions,
    zero_division=0
))

# Random Forest evaluation
print("\nRANDOM FOREST CLASSIFICATION REPORT")

print(classification_report(
    y_val,
    rf_predictions,
    zero_division=0
))


# ==================================================
# CELL 63 [markdown]
# ==================================================
# MD: 
# MD: ### Observation – Classification Report
# MD: 
# MD: Both Decision Tree and Random Forest were
# MD: evaluated using precision, recall, F1-score
# MD: and accuracy.
# MD: 
# MD: Decision Tree achieved a macro F1-score of 0.53,
# MD: whereas Random Forest achieved 0.74.
# MD: 
# MD: Random Forest performed better across all
# MD: reported macro evaluation metrics.
# MD: 
# MD: Therefore, Random Forest was selected as the
# MD: better-performing model for further evaluation.
# MD: 
# MD: Some minority classes still showed lower recall,
# MD: indicating that class imbalance affects
# MD: classification performance.


# ==================================================
# CELL 64 [markdown]
# ==================================================
# MD: 
# MD: ### 6.4 Stratified K-Fold Cross-Validation
# MD: 
# MD: Cross-validation is a model evaluation technique
# MD: used to assess model performance on different
# MD: subsets of data.
# MD: 
# MD: Stratified K-Fold divides the training dataset
# MD: into K folds while maintaining class proportions.
# MD: 
# MD: In this project, 3-fold Stratified Cross-Validation
# MD: is applied to the Random Forest classifier.
# MD: 
# MD: The model is trained and evaluated three times
# MD: using different folds.
# MD: 
# MD: The average accuracy is calculated to understand
# MD: the consistency of model performance.


# ==================================================
# CELL 65 [code]
# ==================================================

# ============================================
# 6.4 STRATIFIED K-FOLD CROSS-VALIDATION
# ============================================

from sklearn.model_selection import StratifiedKFold, cross_val_score

# Create 3-fold stratified cross-validation
skf = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

# Perform cross-validation
cv_scores = cross_val_score(
    rf_model,
    X_train,
    y_train,
    cv=skf,
    scoring="accuracy",
    n_jobs=-1
)

print("Cross-validation scores:", cv_scores)

print("\nMean CV Accuracy:",
      round(cv_scores.mean() * 100, 2), "%")

print("Standard Deviation:",
      round(cv_scores.std() * 100, 2), "%")


# ==================================================
# CELL 66 [markdown]
# ==================================================
# MD: 
# MD: ### Observation – Cross-Validation
# MD: 
# MD: Stratified 3-Fold Cross-Validation was performed
# MD: using the Random Forest classifier.
# MD: 
# MD: The model achieved a mean cross-validation
# MD: accuracy of 78.54%.
# MD: 
# MD: The standard deviation was 0.15 percentage points,
# MD: showing consistent accuracy across the three folds.
# MD: 
# MD: This indicates that the model performs consistently
# MD: across different training and validation subsets.
# MD: 


# ==================================================
# CELL 67 [markdown]
# ==================================================
# MD: 
# MD: ### 6.5 Final Model Evaluation
# MD: 
# MD: The Random Forest classifier is evaluated using
# MD: the separate testing dataset.
# MD: 
# MD: The testing dataset contains 8,146 images
# MD: that were not used during model training.
# MD: 
# MD: Final accuracy, precision, recall and F1-score
# MD: are calculated to measure the model's performance
# MD: on unseen data.


# ==================================================
# CELL 68 [code]
# ==================================================

# ============================================
# 6.5 FINAL MODEL EVALUATION
# ============================================

from sklearn.metrics import (
    accuracy_score,
    classification_report
)

# Predict testing dataset
test_predictions = rf_model.predict(X_test)

# Calculate testing accuracy
test_accuracy = accuracy_score(
    y_test,
    test_predictions
)

print("FINAL RANDOM FOREST TEST RESULTS")

print("\nTesting Accuracy:",
      round(test_accuracy * 100, 2), "%")

# Detailed evaluation
print("\nClassification Report:")

print(classification_report(
    y_test,
    test_predictions,
    zero_division=0
))


# ==================================================
# CELL 69 [markdown]
# ==================================================
# MD: 
# MD: ### Observation – Final Testing
# MD: 
# MD: The Random Forest classifier was evaluated on
# MD: 8,146 unseen testing images.
# MD: 
# MD: It achieved a testing accuracy of 80.28%,
# MD: with a macro F1-score of 0.75.
# MD: 
# MD: The validation accuracy was 80.70%, showing
# MD: a small difference of 0.42 percentage points.
# MD: 
# MD: The results indicate that the model performs
# MD: reasonably well on unseen data.
# MD: 
# MD: However, some minority classes have lower recall,
# MD: which indicates scope for further improvement.
# MD: 


# ==================================================
# CELL 70 [markdown]
# ==================================================
# MD: 
# MD: ### 6.6 Confusion Matrix
# MD: 
# MD: A confusion matrix is used to evaluate the
# MD: performance of a classification model.
# MD: 
# MD: It compares actual class labels with predicted
# MD: class labels.
# MD: 
# MD: The diagonal elements represent correctly
# MD: classified samples, while other elements
# MD: represent misclassifications.
# MD: 
# MD: In this project, a 38 × 38 confusion matrix
# MD: is generated for the Random Forest classifier.


# ==================================================
# CELL 71 [code]
# ==================================================

# ============================================
# 6.6 IMPROVED CONFUSION MATRIX
# ============================================

from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Create a larger figure
fig, ax = plt.subplots(figsize=(18, 16))

# Display confusion matrix without cell numbers
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm
)

disp.plot(
    ax=ax,
    cmap="Blues",
    include_values=False,
    xticks_rotation=90,
    colorbar=True
)

plt.title(
    "Random Forest - Confusion Matrix",
    fontsize=16
)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")

plt.tight_layout()

# Save improved graph
plt.savefig(
    "/content/AgriGenius/outputs/graphs/confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Improved confusion matrix generated!")
print("Matrix shape:", cm.shape)


# ==================================================
# CELL 72 [markdown]
# ==================================================
# MD: 
# MD: ### Observation – Confusion Matrix
# MD: 
# MD: The confusion matrix of size 38 × 38 was
# MD: generated for the Random Forest classifier.
# MD: 
# MD: Most of the higher prediction counts are
# MD: concentrated along the main diagonal,
# MD: indicating correct classification.
# MD: 
# MD: Some off-diagonal values indicate that certain
# MD: plant disease classes are misclassified.
# MD: 
# MD: The confusion matrix provides a visual
# MD: representation of the model's classification
# MD: performance across all 38 classes.


# ==================================================
# CELL 73 [markdown]
# ==================================================
# MD: 
# MD: ## 7. Model Saving and Deployment
# MD: 
# MD: Model deployment is the process of making a
# MD: trained machine learning model available for
# MD: future predictions.
# MD: 
# MD: Instead of training the model every time,
# MD: we save it and reuse it when required.
# MD: 
# MD: ### 7.1 Saving the Random Forest Model
# MD: 
# MD: The trained Random Forest classifier is saved
# MD: using the Joblib library.
# MD: 
# MD: The saved model can be loaded later to predict
# MD: plant diseases without repeating model training.


# ==================================================
# CELL 74 [code]
# ==================================================

# ============================================
# 7.1 SAVE RANDOM FOREST MODEL
# ============================================

import joblib
import os

MODEL_DIR = "/content/AgriGenius/models"

# Save trained Random Forest model
model_path = os.path.join(
    MODEL_DIR,
    "random_forest_model.pkl"
)

joblib.dump(rf_model, model_path)

print("Random Forest model saved successfully!")
print("\nModel location:")
print(model_path)

# Verify saved model
print("\nFile exists:", os.path.exists(model_path))


# ==================================================
# CELL 75 [markdown]
# ==================================================
# MD: 
# MD: ### 7.2 Loading the Saved Model
# MD: 
# MD: The saved Random Forest model is loaded using
# MD: the Joblib library.
# MD: 
# MD: The loaded model is tested using a sample
# MD: from the testing dataset.
# MD: 
# MD: Its prediction is compared with the prediction
# MD: from the original trained model to verify
# MD: successful model saving and loading.


# ==================================================
# CELL 76 [code]
# ==================================================

# ============================================
# 7.2 LOAD AND VERIFY SAVED MODEL
# ============================================

# Load saved model
loaded_model = joblib.load(model_path)

print("Saved model loaded successfully!")

# Select one testing sample
sample_index = 0

sample_features = X_test[sample_index].reshape(1, -1)

# Predict using original model
original_prediction = rf_model.predict(sample_features)

# Predict using loaded model
loaded_prediction = loaded_model.predict(sample_features)

print("\nOriginal model prediction:", original_prediction[0])
print("Loaded model prediction:", loaded_prediction[0])

# Verify predictions
if original_prediction[0] == loaded_prediction[0]:
    print("\nVerification successful!")
    print("Both models produced the same prediction.")
else:
    print("\nVerification failed!")


# ==================================================
# CELL 77 [markdown]
# ==================================================
# MD: 
# MD: ### 7.3 Converting Predicted Labels into Disease Names
# MD: 
# MD: The machine learning model predicts numerical
# MD: class labels.
# MD: 
# MD: The LabelEncoder is used to convert these
# MD: numerical predictions into their corresponding
# MD: plant disease names.
# MD: 
# MD: This makes the prediction understandable to users.


# ==================================================
# CELL 78 [code]
# ==================================================

# ============================================
# 7.3 DISPLAY PREDICTED DISEASE NAME
# ============================================

# Convert numerical prediction into disease name
predicted_class = label_encoder.inverse_transform(
    loaded_prediction
)[0]

# Get actual class name
actual_class = label_encoder.inverse_transform(
    y_test[sample_index].reshape(1)
)[0]

print("Predicted Disease:", predicted_class)
print("Actual Disease:", actual_class)


# ==================================================
# CELL 79 [markdown]
# ==================================================
# MD: 
# MD: ### Observation – Disease Prediction
# MD: 
# MD: The saved Random Forest model was used to
# MD: predict the disease class of a testing image.
# MD: 
# MD: The predicted disease was Tomato Late Blight,
# MD: which matched the actual disease label.
# MD: 
# MD: This verifies that the model can generate
# MD: disease predictions and convert numerical
# MD: class labels into readable disease names.


# ==================================================
# CELL 80 [markdown]
# ==================================================
# MD: 
# MD: ### 7.4 Interactive Plant Disease Prediction
# MD: 
# MD: An interactive prediction interface is developed
# MD: using Gradio.
# MD: 
# MD: The user uploads a plant leaf image.
# MD: 
# MD: The system extracts 29 colour and texture
# MD: features from the image and passes them to
# MD: the saved Random Forest model.
# MD: 
# MD: The predicted numerical label is converted
# MD: into the corresponding plant disease name.


# ==================================================
# CELL 81 [code]
# ==================================================

# ============================================
# 7.4 INTERACTIVE PREDICTION USING GRADIO
# ============================================

import gradio as gr
import cv2
import numpy as np

def predict_disease(image):

    # Save uploaded image temporarily
    temp_path = "/content/AgriGenius/uploaded_leaf.jpg"

    # Convert RGB image to BGR for OpenCV
    image_bgr = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2BGR
    )

    cv2.imwrite(temp_path, image_bgr)

    # Extract 29 features
    features = extract_features(temp_path)

    if features is None:
        return "Unable to process image."

    # Predict disease
    prediction = loaded_model.predict(
        features.reshape(1, -1)
    )

    # Convert label into disease name
    disease_name = label_encoder.inverse_transform(
        prediction
    )[0]

    return disease_name.replace("___", " - ")


# Create Gradio interface
demo = gr.Interface(
    fn=predict_disease,
    inputs=gr.Image(type="numpy", label="Upload Plant Leaf Image"),
    outputs=gr.Textbox(label="Predicted Plant Disease"),
    title="AgriGenius - Plant Disease Detection",
    description="Upload a plant leaf image to predict its disease."
)

demo.launch(share=True)


# ==================================================
# CELL 82 [markdown]
# ==================================================
# MD: 
# MD: ### Limitations of the Model
# MD: 
# MD: 1. The model was trained using the PlantVillage dataset.
# MD: 2. It performs better on images similar to its training dataset.
# MD: 3. Real-world images may have different backgrounds,
# MD:    lighting conditions and image orientations.
# MD: 4. The model uses handcrafted colour and texture
# MD:    features, which may not capture all disease patterns.
# MD: 5. Further training with real-world plant images
# MD:    can improve its generalization ability.


# ==================================================
# CELL 83 [markdown]
# ==================================================
# MD: 
# MD: ### 7.5 Confidence-Based Prediction Analysis
# MD: 
# MD: The Random Forest model provides prediction
# MD: probabilities for each of the 38 classes.
# MD: 
# MD: The highest probability represents the model's
# MD: confidence in its predicted class.
# MD: 
# MD: The validation dataset is used to study confidence
# MD: scores and identify a suitable warning threshold.
# MD: 
# MD: Low-confidence predictions will be flagged
# MD: for user verification.


# ==================================================
# CELL 84 [code]
# ==================================================

# ============================================
# 7.5 CONFIDENCE ANALYSIS
# ============================================

# Get prediction probabilities on validation data
val_probabilities = loaded_model.predict_proba(X_val)

# Get highest probability for each image
val_confidence = np.max(val_probabilities, axis=1)

# Get predicted classes
val_predicted = loaded_model.predict(X_val)

# Check whether predictions are correct
val_correct = (val_predicted == y_val)

print("CONFIDENCE ANALYSIS")
print("-------------------")

print("Average confidence:",
      round(np.mean(val_confidence) * 100, 2), "%")

print("Minimum confidence:",
      round(np.min(val_confidence) * 100, 2), "%")

print("Maximum confidence:",
      round(np.max(val_confidence) * 100, 2), "%")

# Examine possible warning thresholds
for threshold in [0.50, 0.60, 0.70, 0.80]:

    accepted = val_confidence >= threshold

    coverage = np.mean(accepted) * 100

    if np.sum(accepted) > 0:
        accepted_accuracy = np.mean(
            val_correct[accepted]
        ) * 100
    else:
        accepted_accuracy = 0

    print(f"\nThreshold: {threshold * 100:.0f}%")
    print("Images accepted:", round(coverage, 2), "%")
    print("Accuracy on accepted images:",
          round(accepted_accuracy, 2), "%")


# ==================================================
# CELL 85 [markdown]
# ==================================================
# MD: 
# MD: ### 7.6 Detecting Unfamiliar Images
# MD: 
# MD: An unfamiliar-image detection mechanism is
# MD: introduced using nearest-neighbour distance.
# MD: 
# MD: The extracted features of an input image are
# MD: compared with features from the training dataset.
# MD: 
# MD: Images that are substantially different from
# MD: the training data can be flagged as unfamiliar.
# MD: 
# MD: This mechanism is used along with the model's
# MD: prediction confidence to reduce unreliable
# MD: predictions.


# ==================================================
# CELL 86 [code]
# ==================================================

# ============================================
# 7.6 UNFAMILIAR IMAGE DETECTION
# ============================================

from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

# Standardize features for distance comparison
feature_scaler = StandardScaler()

X_train_scaled = feature_scaler.fit_transform(X_train)
X_val_scaled = feature_scaler.transform(X_val)

# Find nearest training image for each validation image
nearest_model = NearestNeighbors(
    n_neighbors=1,
    metric="euclidean",
    n_jobs=-1
)

nearest_model.fit(X_train_scaled)

val_distances, _ = nearest_model.kneighbors(X_val_scaled)

# Set threshold using 99th percentile of validation distances
distance_threshold = np.percentile(
    val_distances[:, 0],
    99
)

print("Unfamiliar-image detector calibrated!")

print("Distance threshold:",
      round(distance_threshold, 4))

print("Validation images within threshold:",
      round(np.mean(
          val_distances[:, 0] <= distance_threshold
      ) * 100, 2), "%")


# ==================================================
# CELL 87 [markdown]
# ==================================================
# MD: 
# MD: ### 7.7 Safe Plant Disease Prediction
# MD: 
# MD: The confidence-based prediction mechanism and
# MD: unfamiliar-image detector are combined.
# MD: 
# MD: The uploaded image is processed using the
# MD: feature extraction function.
# MD: 
# MD: The Random Forest model generates a prediction
# MD: and its confidence score.
# MD: 
# MD: The nearest-neighbour detector checks whether
# MD: the image is similar to the training data.
# MD: 
# MD: A disease prediction is displayed only when
# MD: both checks pass. Otherwise, the system displays
# MD: a warning asking the user to verify the image.


# ==================================================
# CELL 88 [code]
# ==================================================

# ============================================
# 7.7 SAFE PREDICTION FUNCTION
# ============================================

CONFIDENCE_THRESHOLD = 0.70

def safe_predict(image):

    if image is None:
        return "Please upload an image."

    # Save uploaded image
    temp_path = "/content/AgriGenius/uploaded_leaf.jpg"

    image_bgr = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2BGR
    )

    cv2.imwrite(temp_path, image_bgr)

    # Extract features
    features = extract_features(temp_path)

    if features is None:
        return "Unable to process this image."

    # Scale features for distance checking
    scaled_features = feature_scaler.transform(
        features.reshape(1, -1)
    )

    # Calculate nearest training distance
    distance, _ = nearest_model.kneighbors(
        scaled_features
    )

    distance = distance[0][0]

    # Predict class and confidence
    probabilities = loaded_model.predict_proba(
        features.reshape(1, -1)
    )

    predicted_index = np.argmax(probabilities[0])

    confidence = probabilities[0][predicted_index]

    # Check unfamiliar image
    if distance > distance_threshold:
        return (
            "⚠️ UNFAMILIAR IMAGE\n"
            "This image differs from the training data.\n"
            "Reliable disease prediction is unavailable."
        )

    # Check confidence
    if confidence < CONFIDENCE_THRESHOLD:
        return (
            "⚠️ LOW CONFIDENCE\n"
            "The model is uncertain about this prediction.\n"
            "Please upload a clearer leaf image."
        )

    # Convert label to disease name
    disease_name = label_encoder.inverse_transform(
        [predicted_index]
    )[0]

    return (
        f"Predicted Disease: {disease_name.replace('___', ' - ')}\n"
        f"Model Confidence: {confidence * 100:.2f}%\n"
        "Note: This prediction is not a confirmed diagnosis."
    )


print("Safe prediction function created successfully!")


# ==================================================
# CELL 89 [markdown]
# ==================================================
# MD: 
# MD: ### 7.8 Gradio Deployment
# MD: 
# MD: Gradio provides a simple web interface for
# MD: interacting with the trained machine learning model.
# MD: 
# MD: Users can upload a plant image.
# MD: 
# MD: The safe prediction function checks the image
# MD: using prediction confidence and feature distance.
# MD: 
# MD: The interface displays a disease prediction
# MD: or an appropriate warning.


# ==================================================
# CELL 90 [code]
# ==================================================

# ============================================
# 7.8 GRADIO DEPLOYMENT
# ============================================

import gradio as gr

safe_demo = gr.Interface(
    fn=safe_predict,
    inputs=gr.Image(type="numpy", label="Upload Plant Image"),
    outputs=gr.Textbox(label="Prediction Result"),
    title="AgriGenius - Plant Disease Detection",
    description=(
        "Upload a plant leaf image to check for "
        "possible diseases. Predictions are not "
        "a confirmed diagnosis."
    )
)

safe_demo.launch(share=True)


# ==================================================
# CELL 91 [code]
# ==================================================

# Launch Gradio inside Google Colab
safe_demo.launch(
    share=False,
    debug=True
)


# ==================================================
# CELL 92 [markdown]
# ==================================================
# MD: 
# MD: ## 8. Leaf Validation Using MobileNetV2
# MD: 
# MD: A separate binary image classification model is
# MD: developed to distinguish plant leaf images from
# MD: unrelated images.
# MD: 
# MD: The PlantVillage dataset is used to prepare the
# MD: leaf image category.
# MD: 
# MD: A separate non-leaf image collection is required
# MD: to train the second category.
# MD: 
# MD: MobileNetV2 is used as a pretrained feature
# MD: extractor for this task.


# ==================================================
# CELL 93 [code]
# ==================================================

# ============================================
# 8.1 INSPECT LEAF DATASET
# ============================================

import os

# Existing PlantVillage Color dataset path
leaf_dataset_path = os.path.join(
    download_path,
    "plantvillage dataset",
    "color"
)

# Check dataset directory
if os.path.exists(leaf_dataset_path):

    leaf_classes = os.listdir(leaf_dataset_path)

    total_leaf_images = sum(
        len([
            f for f in os.listdir(
                os.path.join(leaf_dataset_path, cls)
            )
            if f.lower().endswith(
                (".jpg", ".jpeg", ".png")
            )
        ])
        for cls in leaf_classes
    )

    print("Leaf dataset found!")
    print("Number of classes:", len(leaf_classes))
    print("Total leaf images:", total_leaf_images)
    print("Dataset path:", leaf_dataset_path)

else:
    print("Dataset path not found. Please check download_path.")


# ==================================================
# CELL 94 [markdown]
# ==================================================
# MD: 
# MD: ### 8.2 Creating the Binary Classification Dataset
# MD: 
# MD: Two categories are prepared:
# MD: 
# MD: 1. Leaf – PlantVillage leaf images.
# MD: 2. Non-leaf – Images of unrelated objects.
# MD: 
# MD: The dataset will be organized into separate
# MD: folders for training, validation and testing.


# ==================================================
# CELL 95 [code]
# ==================================================

# ============================================
# 8.2 CREATE LEAF VALIDATION FOLDERS
# ============================================

import os

validation_dataset_path = "/content/AgriGenius/data/leaf_validation"

for split in ["train", "validation", "test"]:
    for category in ["leaf", "non_leaf"]:
        folder = os.path.join(
            validation_dataset_path,
            split,
            category
        )
        os.makedirs(folder, exist_ok=True)

print("Binary classification folders created!")

for split in ["train", "validation", "test"]:
    print(split, ":", os.listdir(
        os.path.join(validation_dataset_path, split)
    ))


# ==================================================
# CELL 96 [markdown]
# ==================================================
# MD: 
# MD: ### 8.3 Downloading Non-Leaf Images
# MD: 
# MD: The CIFAR-10 dataset is used as an initial
# MD: source of non-leaf images.
# MD: 
# MD: It contains ten categories, including vehicles
# MD: and animals.
# MD: 
# MD: These images are used as negative examples
# MD: for binary classification.


# ==================================================
# CELL 97 [code]
# ==================================================

# ============================================
# 8.3 DOWNLOAD CIFAR-10 DATASET
# ============================================

from tensorflow.keras.datasets import cifar10
import numpy as np

# Download CIFAR-10
(cifar_train_images, cifar_train_labels), (
    cifar_test_images, cifar_test_labels
) = cifar10.load_data()

# Combine images
non_leaf_images = np.concatenate(
    [cifar_train_images, cifar_test_images],
    axis=0
)

non_leaf_labels = np.concatenate(
    [cifar_train_labels, cifar_test_labels],
    axis=0
)

cifar_classes = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

print("CIFAR-10 downloaded successfully!")
print("Total images:", len(non_leaf_images))
print("Image shape:", non_leaf_images.shape[1:])
print("Number of categories:", len(cifar_classes))
print("Categories:", cifar_classes)


# ==================================================
# CELL 98 [markdown]
# ==================================================
# MD: 
# MD: ### 8.4 Dataset Sampling and Splitting
# MD: 
# MD: A balanced dataset containing 2,000 leaf images
# MD: and 2,000 non-leaf images is prepared.
# MD: 
# MD: The dataset is divided into:
# MD: - 70% training data
# MD: - 15% validation data
# MD: - 15% testing data
# MD: 
# MD: A fixed random seed is used for reproducibility.
# MD: All images are resized to 224 × 224 pixels.


# ==================================================
# CELL 99 [code]
# ==================================================

# ============================================
# 8.4 SAMPLE, RESIZE AND SPLIT IMAGES
# ============================================

import os
import random
from PIL import Image
import numpy as np

random.seed(42)
np.random.seed(42)

# Collect PlantVillage image paths
leaf_paths = []

for class_name in os.listdir(leaf_dataset_path):
    class_path = os.path.join(leaf_dataset_path, class_name)

    if os.path.isdir(class_path):
        for filename in os.listdir(class_path):
            if filename.lower().endswith((".jpg", ".jpeg", ".png")):
                leaf_paths.append(
                    os.path.join(class_path, filename)
                )

# Randomly select 2,000 leaf images
selected_leaf_paths = random.sample(leaf_paths, 2000)

# Select 2,000 CIFAR-10 images
selected_non_leaf = np.random.choice(
    len(non_leaf_images),
    size=2000,
    replace=False
)

# Split indices: 70%, 15%, 15%
def split_indices(total):
    indices = list(range(total))
    random.shuffle(indices)

    return {
        "train": indices[:1400],
        "validation": indices[1400:1700],
        "test": indices[1700:2000]
    }

leaf_splits = split_indices(2000)
non_leaf_splits = split_indices(2000)

# Save leaf images
for split, indices in leaf_splits.items():
    for i, idx in enumerate(indices):
        image = Image.open(
            selected_leaf_paths[idx]
        ).convert("RGB")

        image = image.resize((224, 224))

        image.save(
            os.path.join(
                validation_dataset_path,
                split,
                "leaf",
                f"leaf_{i}.jpg"
            )
        )

# Save non-leaf images
for split, indices in non_leaf_splits.items():
    for i, idx in enumerate(indices):
        image = Image.fromarray(
            non_leaf_images[selected_non_leaf[idx]]
        ).convert("RGB")

        image = image.resize((224, 224))

        image.save(
            os.path.join(
                validation_dataset_path,
                split,
                "non_leaf",
                f"non_leaf_{i}.jpg"
            )
        )

print("Dataset preparation completed!")

for split in ["train", "validation", "test"]:
    for category in ["leaf", "non_leaf"]:
        folder = os.path.join(
            validation_dataset_path, split, category
        )

        print(split, category, ":", len(os.listdir(folder)))


# ==================================================
# CELL 100 [markdown]
# ==================================================
# MD: 
# MD: ### 8.5 Loading and Preprocessing the Dataset
# MD: 
# MD: The prepared image folders are loaded using
# MD: TensorFlow's image_dataset_from_directory function.
# MD: 
# MD: Images are resized to 224 × 224 pixels.
# MD: 
# MD: MobileNetV2 preprocessing is applied to convert
# MD: pixel values into the expected input range.
# MD: 
# MD: The same class mapping is used for all datasets.


# ==================================================
# CELL 101 [code]
# ==================================================

# ============================================
# 8.5 LOAD AND PREPROCESS DATASET
# ============================================

import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

# Load training images
train_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(validation_dataset_path, "train"),
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    class_names=["leaf", "non_leaf"],
    shuffle=True,
    seed=SEED
)

# Load validation images
val_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(validation_dataset_path, "validation"),
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    class_names=["leaf", "non_leaf"],
    shuffle=False
)

# Load testing images
test_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(validation_dataset_path, "test"),
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    class_names=["leaf", "non_leaf"],
    shuffle=False
)

# Apply MobileNetV2 preprocessing
def preprocess_dataset(images, labels):
    images = preprocess_input(images)
    return images, labels

train_ds = train_ds.map(preprocess_dataset)
val_ds = val_ds.map(preprocess_dataset)
test_ds = test_ds.map(preprocess_dataset)

# Optimize dataset loading
AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)
test_ds = test_ds.prefetch(AUTOTUNE)

print("\nDataset loading and preprocessing completed!")
print("Class mapping:", train_ds.class_names if hasattr(train_ds, "class_names") else {"leaf": 0, "non_leaf": 1})


# ==================================================
# CELL 102 [markdown]
# ==================================================
# MD: 
# MD: ### 8.6 Building the MobileNetV2 Model
# MD: 
# MD: Transfer learning is used to build a binary
# MD: image classification model.
# MD: 
# MD: MobileNetV2 pretrained on ImageNet is used
# MD: as the base model.
# MD: 
# MD: The original classification layer is removed.
# MD: The pretrained layers are frozen initially.
# MD: 
# MD: A new classification head is added to predict
# MD: whether an uploaded image is a leaf or non-leaf.


# ==================================================
# CELL 103 [code]
# ==================================================

# ============================================
# 8.6 BUILD MOBILENETV2 MODEL
# ============================================

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models

# Load pretrained MobileNetV2
base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

# Freeze pretrained layers
base_model.trainable = False

# Build binary classification model
leaf_model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.3),
    layers.Dense(1, activation="sigmoid")
])

# Compile model
leaf_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# Display model summary
leaf_model.summary()


# ==================================================
# CELL 104 [markdown]
# ==================================================
# MD: 
# MD: ### 8.7 Training the Leaf Validation Model
# MD: 
# MD: The MobileNetV2 model is trained using the
# MD: prepared binary classification dataset.
# MD: 
# MD: Binary cross-entropy is used as the loss function.
# MD: 
# MD: Adam optimizer updates the trainable parameters.
# MD: 
# MD: Training and validation accuracy are monitored
# MD: to evaluate model learning.


# ==================================================
# CELL 105 [code]
# ==================================================

# ============================================
# 8.7 TRAIN MOBILENETV2
# ============================================

EPOCHS = 5

history = leaf_model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS
)

print("\nLeaf validation model training completed!")


# ==================================================
# CELL 106 [markdown]
# ==================================================
# MD: 
# MD: ### 8.8 Evaluation of Leaf Validation Model
# MD: 
# MD: The trained MobileNetV2 model is evaluated
# MD: using the unseen testing dataset.
# MD: 
# MD: Accuracy, precision, recall and F1-score
# MD: are calculated.
# MD: 
# MD: A confusion matrix is generated to examine
# MD: correct and incorrect classifications.


# ==================================================
# CELL 107 [code]
# ==================================================

# ============================================
# 8.8 EVALUATE LEAF VALIDATION MODEL
# ============================================

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)
import matplotlib.pyplot as plt
import seaborn as sns

# Actual labels
y_true = np.concatenate([
    labels.numpy().ravel()
    for images, labels in test_ds
])

# Predicted probabilities
y_prob = leaf_model.predict(test_ds)

# Convert probabilities to class labels
y_pred = (y_prob.ravel() >= 0.5).astype(int)

# Calculate accuracy
test_accuracy = accuracy_score(y_true, y_pred)

print("Leaf Validation Test Accuracy:",
      round(test_accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_true,
    y_pred,
    target_names=["Leaf", "Non-leaf"]
))

# Confusion matrix
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Leaf", "Non-leaf"],
    yticklabels=["Leaf", "Non-leaf"]
)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Leaf Validation Confusion Matrix")
plt.show()



# ==================================================
# CELL 108 [markdown]
# ==================================================
# MD: 
# MD: ### 8.9 Saving the Leaf Validation Model
# MD: 
# MD: The trained MobileNetV2 binary classification
# MD: model is saved for future use.
# MD: 
# MD: The saved model can be loaded during deployment
# MD: without repeating the training process.


# ==================================================
# CELL 109 [code]
# ==================================================

# ============================================
# 8.9 SAVE LEAF VALIDATION MODEL
# ============================================

leaf_model_path = (
    "/content/AgriGenius/models/leaf_validation_model.keras"
)

leaf_model.save(leaf_model_path)

print("Leaf validation model saved successfully!")
print("Model path:", leaf_model_path)
print("File exists:", os.path.exists(leaf_model_path))


# ==================================================
# CELL 110 [markdown]
# ==================================================
# MD: 
# MD: ### 8.10 Integrating Leaf Validation and Disease Classification
# MD: 
# MD: The MobileNetV2 leaf validation model is
# MD: integrated with the Random Forest disease
# MD: classification model.
# MD: 
# MD: The leaf validation model acts as the first
# MD: stage of image verification.
# MD: 
# MD: Only images classified as leaves are passed
# MD: to the disease classification stage.
# MD: 
# MD: The existing confidence and unfamiliar-image
# MD: checks are retained.


# ==================================================
# CELL 111 [code]
# ==================================================

# ============================================
# 8.10 INTEGRATE BOTH MODELS
# ============================================

# Load saved leaf validation model
loaded_leaf_model = tf.keras.models.load_model(
    leaf_model_path
)

def agri_genius_predict(image):

    if image is None:
        return "Please upload an image."

    # Resize image for MobileNetV2
    resized_image = tf.image.resize(
        image,
        (224, 224)
    )

    # Apply MobileNetV2 preprocessing
    processed_image = preprocess_input(
        resized_image
    )

    # Predict leaf or non-leaf
    leaf_probability = loaded_leaf_model.predict(
        np.expand_dims(processed_image, axis=0),
        verbose=0
    )[0][0]

    # Class 0 = Leaf, Class 1 = Non-leaf
    non_leaf_probability = leaf_probability
    leaf_probability = 1 - non_leaf_probability

    # Reject non-leaf images
    if non_leaf_probability >= 0.5:

        return (
            "❌ NON-LEAF IMAGE DETECTED\n"
            "Please upload a clear plant leaf image."
        )

    # Continue to disease prediction
    return safe_predict(image)


print("Both models loaded successfully!")
print("Integrated prediction function created!")


# ==================================================
# CELL 112 [code]
# ==================================================

# ============================================
# NEW CELL 1: CREATE IMAGE EMBEDDING EXTRACTOR
# ============================================

import tensorflow as tf
import numpy as np

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Load pretrained MobileNetV2 without its final classification layer.
# Global average pooling converts each image into a feature vector.
embedding_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    pooling="avg",
    input_shape=(224, 224, 3)
)

# Freeze the pretrained model because we are using it
# only to extract image features.
embedding_model.trainable = False

def extract_image_embedding(image):
    # Resize the uploaded image to the model's expected size.
    image = tf.image.resize(image, (224, 224))

    # Convert pixel values using MobileNetV2 preprocessing.
    image = preprocess_input(image)

    # Add a batch dimension because the model expects batches.
    image = tf.expand_dims(image, axis=0)

    # Extract the image embedding.
    embedding = embedding_model.predict(
        image,
        verbose=0
    )

    # Normalize the embedding for cosine similarity comparison.
    embedding = embedding / (
        np.linalg.norm(embedding, axis=1, keepdims=True) + 1e-10
    )

    return embedding[0]

print("Image embedding extractor is ready!")


# ==================================================
# CELL 113 [markdown]
# ==================================================
# MD: 
# MD: ### 8.11 Final AgriGenius Interface
# MD: 
# MD: The integrated system is deployed using Gradio.
# MD: 
# MD: The interface accepts an uploaded image and
# MD: passes it through the leaf validation model
# MD: and disease classification model.
# MD: 
# MD: The final output displays either a non-leaf
# MD: warning, an uncertainty warning, or a disease
# MD: prediction.


# ==================================================
# CELL 114 [code]
# ==================================================

# ============================================
# 8.11 FINAL GRADIO APPLICATION
# ============================================

# Stop previous Gradio interface if running
try:
    safe_demo.close()
except:
    pass

# Create integrated interface
agri_demo = gr.Interface(
    fn=agri_genius_predict,
    inputs=gr.Image(
        type="numpy",
        label="Upload Plant Image"
    ),
    outputs=gr.Textbox(
        label="AgriGenius Prediction"
    ),
    title="AgriGenius - Smart Plant Disease Detection",
    description=(
        "First validates the uploaded image, "
        "then checks for possible plant diseases. "
        "Predictions are not confirmed diagnoses."
    )
)

# Launch inside Google Colab
agri_demo.launch(
    share=False,
    debug=True
)


# ==================================================
# CELL 115 [markdown]
# ==================================================
# MD: 
# MD: ## 9. Final Model Evaluation and Results
# MD: 
# MD: AgriGenius uses two machine learning models.
# MD: 
# MD: 1. MobileNetV2 performs binary classification to
# MD:    distinguish leaf images from non-leaf images.
# MD: 
# MD: 2. Random Forest performs multiclass classification
# MD:    to identify 38 plant disease categories.
# MD: 
# MD: Both models are evaluated using their respective
# MD: testing datasets.
# MD: 
# MD: The evaluation includes accuracy, precision,
# MD: recall and F1-score.
# MD: 
# MD: The results are used to understand model performance
# MD: and identify limitations.


# ==================================================
# CELL 116 [code]
# ==================================================

# ============================================
# 9.1 FINAL MODEL EVALUATION SUMMARY
# ============================================

import pandas as pd
import os

# Results obtained during actual testing
evaluation_results = pd.DataFrame({
    "Model": [
        "MobileNetV2 - Leaf Validation",
        "Random Forest - Disease Classification"
    ],
    "Task": [
        "Binary Classification",
        "38-Class Multiclass Classification"
    ],
    "Test Accuracy (%)": [
        test_accuracy * 100,
        80.28
    ],
    "Macro Precision": [
        1.00,
        0.80
    ],
    "Macro Recall": [
        1.00,
        0.73
    ],
    "Macro F1 Score": [
        1.00,
        0.75
    ]
})

print("FINAL MODEL EVALUATION")
display(evaluation_results)

# Save evaluation results
evaluation_path = (
    "/content/AgriGenius/outputs/results/"
    "final_model_evaluation.csv"
)

evaluation_results.to_csv(
    evaluation_path,
    index=False
)

print("\nEvaluation results saved successfully!")
print("File:", evaluation_path)
print("File exists:", os.path.exists(evaluation_path))


# ==================================================
# CELL 117 [markdown]
# ==================================================
# MD: 
# MD: ## 10. Limitations and Future Scope
# MD: 
# MD: ### Limitations
# MD: 
# MD: 1. The PlantVillage dataset mainly contains controlled
# MD:    plant images and may not represent all field conditions.
# MD: 
# MD: 2. The Random Forest model uses handcrafted colour
# MD:    and texture features.
# MD: 
# MD: 3. The leaf validation model was trained using
# MD:    PlantVillage and CIFAR-10 images. Its performance
# MD:    on diverse real-world images requires further testing.
# MD: 
# MD: 4. The system may not correctly identify every
# MD:    unfamiliar plant disease or unsupported crop.
# MD: 
# MD: ### Future Scope
# MD: 
# MD: 1. Add more real-world plant images captured under
# MD:    different lighting and environmental conditions.
# MD: 
# MD: 2. Improve leaf validation using diverse leaf and
# MD:    non-leaf datasets.
# MD: 
# MD: 3. Explore deep learning models for improved
# MD:    disease classification.
# MD: 
# MD: 4. Add support for more crops and plant diseases.
# MD: 
# MD: 5. Integrate expert recommendations and treatment
# MD:    suggestions after reliable disease identification.


# ==================================================
# CELL 118 [code]
# ==================================================

# ============================================
# DEPLOYMENT 1: SAVE ALL MODEL ARTIFACTS
# ============================================

import joblib
import os

deployment_path = "/content/AgriGenius/deployment"
os.makedirs(deployment_path, exist_ok=True)

# Save Random Forest and its supporting components
joblib.dump(
    {
        "random_forest": loaded_model,
        "feature_scaler": feature_scaler,
        "nearest_model": nearest_model,
        "label_encoder": label_encoder,
        "distance_threshold": distance_threshold,
        "confidence_threshold": CONFIDENCE_THRESHOLD
    },
    os.path.join(deployment_path, "disease_pipeline.pkl")
)

# Save MobileNetV2 leaf validation model
loaded_leaf_model.save(
    os.path.join(deployment_path, "leaf_validation_model.keras")
)

print("Deployment artifacts saved!")

for filename in os.listdir(deployment_path):
    filepath = os.path.join(deployment_path, filename)
    print(filename, "-", round(os.path.getsize(filepath) / (1024 * 1024), 2), "MB")


# ==================================================
# CELL 119 [code]
# ==================================================

# ============================================
# PHASE 2.1 - INSPECT MODEL SIZE
# ============================================

import os
import joblib
import numpy as np

pipeline_path = (
    "/content/AgriGenius/deployment/disease_pipeline.pkl"
)

# Load saved pipeline
pipeline = joblib.load(pipeline_path)

print("RANDOM FOREST PIPELINE INSPECTION")
print("-" * 45)

# Inspect individual components
for name, obj in pipeline.items():

    if name == "random_forest":
        print("\nRandom Forest")
        print("Number of trees:", len(obj.estimators_))

        total_nodes = sum(
            tree.tree_.node_count
            for tree in obj.estimators_
        )

        print("Total tree nodes:", total_nodes)

    elif name == "nearest_model":
        print("\nNearest Neighbour Model")
        print("Stored training samples:",
              pipeline["nearest_model"]._fit_X.shape[0])

        print("Stored feature count:",
              pipeline["nearest_model"]._fit_X.shape[1])

    elif name == "feature_scaler":
        print("\nFeature Scaler")
        print("Number of features:", obj.n_features_in_)

    elif name == "label_encoder":
        print("\nLabel Encoder")
        print("Number of classes:", len(obj.classes_))

    elif name in ["distance_threshold", "confidence_threshold"]:
        print("\n" + name, ":", obj)

print("\nPipeline file size:",
      round(os.path.getsize(pipeline_path) / (1024**2), 2),
      "MB")


# ==================================================
# CELL 120 [code]
# ==================================================

# ============================================
# PHASE 2.2 - COMPONENT SIZE ANALYSIS
# ============================================

import joblib
import os

component_sizes = {}

for name, obj in pipeline.items():

    temp_path = f"/content/{name}.pkl"

    joblib.dump(obj, temp_path, compress=0)

    size_mb = os.path.getsize(temp_path) / (1024 * 1024)

    component_sizes[name] = size_mb

    print(f"{name}: {size_mb:.2f} MB")

    os.remove(temp_path)

print("\nIndividual component size analysis completed!")


# ==================================================
# CELL 121 [markdown]
# ==================================================
# MD: 
# MD: ### 2.3 Random Forest Model Compression
# MD: 
# MD: Joblib compression is used to reduce the storage
# MD: size of the trained Random Forest model.
# MD: 
# MD: The original trained model remains unchanged.
# MD: 
# MD: Different compression levels are compared to
# MD: identify a suitable deployment format.


# ==================================================
# CELL 122 [code]
# ==================================================

# ============================================
# PHASE 2.3 - COMPARE COMPRESSION LEVELS
# ============================================

import joblib
import os
import time

rf_model = pipeline["random_forest"]

for level in [0, 3, 5]:

    output_path = f"/content/random_forest_compressed_{level}.pkl"

    start_time = time.time()

    joblib.dump(
        rf_model,
        output_path,
        compress=level
    )

    elapsed = time.time() - start_time

    size_mb = os.path.getsize(output_path) / (1024 * 1024)

    print(f"Compression level: {level}")
    print(f"File size: {size_mb:.2f} MB")
    print(f"Saving time: {elapsed:.2f} seconds")
    print("-" * 35)


# ==================================================
# CELL 123 [code]
# ==================================================

# ============================================
# PHASE 2.4 - VERIFY COMPRESSED MODEL
# ============================================

import joblib
import numpy as np

# Load compressed Random Forest
compressed_rf = joblib.load(
    "/content/random_forest_compressed_3.pkl"
)

# Select 100 actual test samples
X_check = X_test[:100]

# Predictions from original model
original_predictions = loaded_model.predict(X_check)

# Predictions from compressed model
compressed_predictions = compressed_rf.predict(X_check)

# Compare predictions
identical = np.array_equal(
    original_predictions,
    compressed_predictions
)

print("Original and compressed predictions identical:", identical)

print("Matching predictions:",
      np.sum(original_predictions == compressed_predictions),
      "/ 100")

# Compare prediction probabilities
original_probabilities = loaded_model.predict_proba(X_check)
compressed_probabilities = compressed_rf.predict_proba(X_check)

print("Probabilities identical:",
      np.allclose(
          original_probabilities,
          compressed_probabilities,
          rtol=1e-5,
          atol=1e-7
      ))


# ==================================================
# CELL 124 [markdown]
# ==================================================
# MD: 
# MD: ### 2.5 Creating the Optimized Deployment Pipeline
# MD: 
# MD: The compressed Random Forest model is combined
# MD: with the supporting deployment components.
# MD: 
# MD: The pipeline retains:
# MD: - Random Forest classifier
# MD: - Feature scaler
# MD: - Nearest-neighbour detector
# MD: - Label encoder
# MD: - Confidence threshold
# MD: - Distance threshold
# MD: 
# MD: The optimized pipeline is saved for backend deployment.


# ==================================================
# CELL 125 [code]
# ==================================================

# ============================================
# PHASE 2.5 - CREATE OPTIMIZED PIPELINE
# ============================================

import joblib
import os

optimized_pipeline = {
    "random_forest": compressed_rf,
    "feature_scaler": feature_scaler,
    "nearest_model": nearest_model,
    "label_encoder": label_encoder,
    "distance_threshold": distance_threshold,
    "confidence_threshold": CONFIDENCE_THRESHOLD
}

optimized_path = (
    "/content/AgriGenius/deployment/"
    "disease_pipeline_optimized.pkl"
)

# Save with compression level 3
joblib.dump(
    optimized_pipeline,
    optimized_path,
    compress=3
)

optimized_size = (
    os.path.getsize(optimized_path) / (1024 * 1024)
)

print("Optimized deployment pipeline saved!")
print("File:", optimized_path)
print("File size:", round(optimized_size, 2), "MB")
print("File exists:", os.path.exists(optimized_path))


# ==================================================
# CELL 126 [code]
# ==================================================

# ============================================
# PHASE 2.6 - VERIFY SAVED PIPELINE
# ============================================

# Load optimized pipeline
verified_pipeline = joblib.load(optimized_path)

# Extract saved classifier
verified_rf = verified_pipeline["random_forest"]

# Compare predictions
saved_predictions = verified_rf.predict(X_check)

saved_probabilities = verified_rf.predict_proba(X_check)

print(
    "Predictions identical:",
    np.array_equal(original_predictions, saved_predictions)
)

print(
    "Probabilities identical:",
    np.allclose(
        original_probabilities,
        saved_probabilities,
        rtol=1e-5,
        atol=1e-7
    )
)

print(
    "All supporting components present:",
    all(key in verified_pipeline for key in [
        "random_forest",
        "feature_scaler",
        "nearest_model",
        "label_encoder",
        "distance_threshold",
        "confidence_threshold"
    ])
)


# ==================================================
# CELL 127 [code]
# ==================================================

# ============================================
# PHASE 2.7 - DOWNLOAD DEPLOYMENT MODELS
# ============================================

from google.colab import files

# Download MobileNetV2 model
files.download(
    "/content/AgriGenius/deployment/leaf_validation_model.keras"
)

# Download optimized Random Forest pipeline
files.download(
    "/content/AgriGenius/deployment/disease_pipeline_optimized.pkl"
)


