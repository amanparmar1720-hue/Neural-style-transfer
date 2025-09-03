import torch
from PIL import Image
from torchvision import transforms

# We'll use this 'device' variable later to ensure our tensors are on the right
# hardware (GPU or CPU). Checking for it here is a good practice.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Set the desired image size. Larger sizes produce more detailed images but
# require more GPU memory. We use a smaller size for CPU to ensure it runs

# in a reasonable amount of time.
imsize = 512 if torch.cuda.is_available() else 128

# Define the normalization constants for the VGG model.
# These are the standard mean and standard deviation for the ImageNet dataset,
# on which the VGG model was trained.
cnn_normalization_mean = torch.tensor([0.485, 0.456, 0.406]).to(device)
cnn_normalization_std = torch.tensor([0.229, 0.224, 0.225]).to(device)

# The loader pipeline prepares images for the model
loader = transforms.Compose([
    transforms.Resize((imsize, imsize)),  # 1. Resize the image
    transforms.ToTensor(),                # 2. Convert it to a PyTorch Tensor
    transforms.Normalize(mean=cnn_normalization_mean, std=cnn_normalization_std) # 3. Normalize it
])

def image_loader(image_path):
    """
    Opens an image, applies transformations (resize, convert to tensor, normalize),
    and adds a batch dimension.
    
    Args:
        image_path (str): The path to the image file.
        
    Returns:
        torch.Tensor: The processed image as a tensor with shape (1, C, H, W).
    """
    image = Image.open(image_path)
    image_tensor = loader(image)
    image_tensor = image_tensor.unsqueeze(0)
    return image_tensor.to(device, torch.float)

# --- NEW CODE ADDED FOR THIS TASK ---

# Create a new transform to convert a tensor to a PIL image.
# This will be used to display and save our final output.
unloader = transforms.ToPILImage()

def imshow(tensor, title=None):
    """
    Helper function to display a tensor as an image and optionally set a title.
    Reverses the normalization and converts the tensor to a PIL image.
    
    Args:
        tensor (torch.Tensor): The input tensor to display. Shape (1, C, H, W).
        title (str, optional): The title for the image plot. Defaults to None.
    """
    # We need to clone the tensor so that we don't make changes to it in-place
    image = tensor.cpu().clone()
    
    # Remove the fake batch dimension
    image = image.squeeze(0)
    
    # --- The Un-normalization Step ---
    # Create a new class or function for un-normalization if you want to reuse it.
    # For simplicity here, we'll do it manually.
    # For each channel, multiply by the std and add the mean.
    for i in range(3): # For R, G, B channels
        image[i] = image[i] * cnn_normalization_std[i] + cnn_normalization_mean[i]
        
    # Clamp the values to be between 0 and 1
    image = torch.clamp(image, 0, 1)
    
    # Use the 'unloader' transform to convert the tensor to a PIL image
    image = unloader(image)
    
    # Display the image (requires matplotlib)
    # This part is for quick viewing. For saving, you'd just use image.save()
    import matplotlib.pyplot as plt
    plt.imshow(image)
    if title is not None:
        plt.title(title)
    plt.pause(0.001) # Pause a bit so that plots are updated

def tensor_to_pil(tensor):
    """
    A dedicated function to convert a tensor back to a PIL Image without displaying it.
    This is useful for saving the final image.
    """
    image = tensor.cpu().clone()
    image = image.squeeze(0)
    
    for i in range(3):
        image[i] = image[i] * cnn_normalization_std[i] + cnn_normalization_mean[i]
        
    image = torch.clamp(image, 0, 1)
    
    image = unloader(image)
    return image
