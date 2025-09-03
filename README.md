# Neural Style Transfer with PyTorch

A deep learning project that combines the **content of one image** with the **artistic style of another** using a Convolutional Neural Network (CNN).  
This project implements **Neural Style Transfer (NST)** with **PyTorch** and demonstrates how CNN layers encode content and style representations.

---

## Project Overview
Neural Style Transfer (NST) is a computer vision technique that optimizes an image to simultaneously match:
- **Content features** of a base image.
- **Style features** of a reference artwork.

This project uses a **pre-trained VGG19 model** to extract content and style representations from different layers and iteratively updates a generated image until it reflects the desired artistic transformation.

---

## Tech Stack
- **Programming Language**: Python  
- **Libraries**: PyTorch, TorchVision, Pillow, NumPy, Matplotlib  
- **Model**: Pre-trained **VGG19** (ImageNet weights)  

---

## Project Workflow

### 1. Environment Setup & Data Preparation
- Installed PyTorch, TorchVision, Pillow, and helper libraries.
- Loaded content and style images, converted them into tensors, and normalized for VGG input.

### 2. Feature Extraction
- Used a **pre-trained VGG19 model** for feature extraction.
- Identified intermediate layers for **content** and **style representation**.
- Stored extracted feature maps for optimization.

### 3. Defining Loss Functions
- **Content Loss**: Mean Squared Error (MSE) between content features of generated vs base image.  
- **Style Loss**: Based on **Gram matrix** differences between generated and style image features.  
- Combined them with weights (α for content, β for style).

### 4. Optimization
- Initialized the generated image as a copy of the content image.
- Used **Adam optimizer** to iteratively minimize total loss.
- Implemented backpropagation and gradient updates to refine the image.

### 5. Refinement & Experimentation
- Tuned hyperparameters (α/β ratio, learning rate).  
- Experimented with different content and style layers to balance detail vs abstraction.  
- Tested style generalization across multiple artworks.

---

## Results
- Successfully generated stylized images combining real photographs with famous artworks.  
- Showed how deeper CNN layers capture abstract style features while shallow layers capture textures.  

---

## Installation & Usage

```bash
# Clone repo
git clone https://github.com/your-username/neural-style-transfer.git
cd neural-style-transfer

# Create virtual environment
python -m venv venv
source venv/bin/activate   # Linux/Mac
venv\Scripts\activate      # Windows

# Install dependencies
pip install -r requirements.txt

# Run the script
python style_transfer.py
