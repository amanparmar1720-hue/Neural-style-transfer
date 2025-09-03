import torch
import torch.nn as nn
import torch.optim as optim 
from torchvision import models
from utils import image_loader, unloader , tensor_to_pil
import os

# Import the 'device' variable we created in our utils.py script.
from utils import device

# --- Load the VGG19 Model ---
vgg19_model = models.vgg19(pretrained=True).features.to(device).eval()

# --- Define Content and Style Layers ---
content_layers_default = ['21'] # This corresponds to conv4_2
style_layers_default = ['0', '5', '10', '19', '28'] # Corresponds to conv1_1, conv2_1, conv3_1, conv4_1, conv5_1

# --- Freeze all the parameters in the VGG19 model. ---
for parameter in vgg19_model.parameters():
    parameter.requires_grad = False

class StyleAndContentExtractor(nn.Module):
    """
    A custom module that wraps the VGG19 model to act as a feature extractor.
    When an image is passed through this module (via the `forward` method), it
    will return the feature maps from the specified content and style layers.
    """
    def __init__(self):
        """
        The constructor for our feature extractor.
        """
        super(StyleAndContentExtractor, self).__init__()
        # self.features holds the ordered sequence of layers from the VGG19 model.
        self.features = vgg19_model
        
    def forward(self, x):
        """
        This is the forward pass of our module. It takes an input image tensor `x`
        and passes it through the VGG layers. It captures the output (feature map)
        from our target style and content layers and stores them in a dictionary,
        which it then returns.

        Args:
            x (torch.Tensor): The input image tensor.

        Returns:
            dict: A dictionary where keys are layer names (e.g., '21') and values
                  are the corresponding feature map tensors from those layers.
        """
        # Initialize an empty dictionary to store the feature maps we want to capture.
        features = {}

        # Use enumerate to get both the index (i) and the layer object.
        for i, layer in enumerate(self.features):
            # Pass the input tensor 'x' through the current layer.
            x = layer(x)
            
            # The layer's name is its index in the sequence, converted to a string.
            name = str(i)
            
            # If the current layer is one of our target layers...
            if name in style_layers_default or name in content_layers_default:
                # ...save its output feature map in our dictionary.
                features[name] = x
        
        # --- HIGHLIGHT: THE FINAL STEP ---
        # Return the dictionary containing all the captured feature maps.
        # This makes the results of the forward pass available to the calling code.
        return features

print("\n'StyleAndContentExtractor' is now complete and functional.")

# --- NEW CODE FOR THIS TASK ---
# Create the Content Loss module.
# This is implemented as a torch.nn.Module, making it a proper PyTorch layer.

class ContentLoss(nn.Module):
    """
    Computes the content loss between the feature maps of a target image and an input image.
    The loss is the mean-squared error between the two feature maps.
    """
    def __init__(self, target_features):
        """
        Initializes the ContentLoss module.
        """
        super(ContentLoss, self).__init__()
        # The target is stored, detached from the graph, as a fixed constant.
        self.target = target_features.detach()
        # The MSE calculator is created once for efficiency.
        self.loss_function = nn.MSELoss()
        # We can initialize the loss attribute to None.
        self.loss = None

    def forward(self, input_features):
        """
        The forward pass computes the loss and stores it as an attribute.
        
        Args:
            input_features (torch.Tensor): The feature map of the generated image.
        
        Returns:
            torch.Tensor: The input tensor is passed through unmodified. The loss is
                          computed as a side-effect and stored in self.loss.
        """
        # HIGHLIGHT: The core of this task's concept.
        
        # 1. The loss is calculated using our pre-defined loss function.
        # 2. The result (a scalar tensor) is stored in the `self.loss` attribute.
        #    This makes the value accessible from outside the class after the forward
        #    pass has been executed.
        self.loss = self.loss_function(input_features, self.target)
        
        # 3. The original input tensor is returned unmodified. This makes the
        #    module "transparent" to a sequential data flow.
        return input_features

if __name__ == '__main__':
    print("--- Running Unit Test for ContentLoss ---")

    # 1. Create a dummy target feature tensor.
    # The shape mimics a real feature map: (batch_size, channels, height, width)
    # Let's assume a feature map from a deep layer of VGG19.
    # We'll create it on the correct device.
    dummy_target_features = torch.randn(1, 256, 19, 19, device=device)
    print(f"Created a dummy target tensor with shape: {dummy_target_features.shape}")

    # 2. Create a dummy input feature tensor of the exact same shape.
    dummy_input_features = torch.randn(1, 256, 19, 19, device=device)
    print(f"Created a dummy input tensor with shape: {dummy_input_features.shape}")

    # 3. Instantiate our ContentLoss module.
    # We pass the dummy target tensor to its constructor.
    # The module will detach and store this tensor.
    content_loss_module = ContentLoss(dummy_target_features)
    print("\\nInstantiated ContentLoss module.")

    # 4. Perform the forward pass.
    # We call the module instance with the dummy input tensor.
    # This will calculate the loss and store it in the `.loss` attribute.
    print("Performing forward pass...")
    content_loss_module(dummy_input_features)
    
    # 5. Retrieve and inspect the loss.
    # We access the `.loss` attribute that was populated during the forward pass.
    loss_value = content_loss_module.loss
    
    print("\\n--- Test Results ---")
    print(f"Calculated Loss Value: {loss_value.item()}")
    print(f"Shape of the loss tensor: {loss_value.shape}")

    # 6. Verification
    if loss_value.shape == torch.Size([]):
        print("✅ SUCCESS: The loss is a scalar tensor as expected.")
    else:
        print("❌ FAILED: The loss is not a scalar. Check the implementation.")
    print("---------------------------------------")

# --- NEW CODE FOR THIS TASK ---
# Define the function to calculate the Gram Matrix.

def gram_matrix(input_tensor):
    """
    Calculates the Gram Matrix of a given 4D feature map.

    The Gram Matrix is a representation of style, capturing the correlations
    between different feature maps in a layer. It is computed by taking the
    matrix product of the feature map matrix with its transpose and then
    normalizing it.

    Args:
        input_tensor (torch.Tensor): A 4D tensor representing a batch of feature maps.
                                     Shape: (b, c, h, w), where b is batch size (usually 1),
                                     c is number of channels (feature maps),
                                     h is height, and w is width.

    Returns:
        torch.Tensor: The normalized Gram Matrix. Shape: (c, c).
    """
    # 1. Get the dimensions of the input tensor.
    #    b = batch size (1), c = channels, h = height, w = width
    b, c, h, w = input_tensor.size()

    # 2. Reshape the 4D tensor into a 2D matrix.
    #    This creates a matrix where each of the 'c' rows represents a single,
    #    flattened feature map. Shape: (c, h * w)
    features = input_tensor.view(c, h * w)

    # 3. Compute the Gram Matrix.
    #    We perform a matrix multiplication of the 'features' matrix by its
    #    transpose (.t()). The resulting 'G' shape will be (c, c).
    G = torch.mm(features, features.t())

    # --- HIGHLIGHT: NEW CODE FOR THIS TASK ---
    # 4. Normalize the Gram Matrix.
    #    We normalize the values by dividing by the total number of elements
    #    in the feature map. This is to make the style loss independent
    #    of the size of the feature map, which is a crucial step.
    #    We include all dimensions (b, c, h, w) for a complete normalization.
    num_elements = b * c * h * w
    return G.div(num_elements)

class StyleLoss(nn.Module):
    """
    Computes the style loss between the Gram Matrices of a target feature map and an input feature map.
    The loss is the mean-squared error between these two Gram Matrices.
    """
    def __init__(self, target_feature):
        """
        Initializes the StyleLoss module.

        Args:
            target_feature (torch.Tensor): The feature map of the style image for a specific layer.
        """
        super(StyleLoss, self).__init__()
        # 1. We pre-compute the target Gram Matrix and detach it for efficiency.
        target_gram_matrix = gram_matrix(target_feature)
        self.target = target_gram_matrix.detach()

        # HIGHLIGHT: Instantiate the Mean Squared Error loss function once.
        self.loss_function = nn.MSELoss()
        
        # Initialize the loss attribute for clarity.
        self.loss = None

    def forward(self, input_feature):
        """
        The forward pass computes the style loss and stores it as an attribute.

        Args:
            input_feature (torch.Tensor): The feature map of the generated image for the same layer.

        Returns:
            torch.Tensor: The input tensor is passed through unmodified.
        """
        # 1. We compute the Gram Matrix for the input feature map on-the-fly.
        input_gram_matrix = gram_matrix(input_feature)

        # HIGHLIGHT: Calculate the MSE between the two Gram Matrices.
        # This gives us a scalar value representing the style difference for this layer.
        self.loss = self.loss_function(input_gram_matrix, self.target)
        
        # 2. Return the original input feature map, making this a transparent layer.
        return input_feature
    

# Step 1: Load content and style images
content_image = image_loader(r"C:\Users\ASUS\Desktop\neural-style-transfer\images\content.jpg")
style_image = image_loader(r"C:\Users\ASUS\Desktop\neural-style-transfer\images\style.jpg")

# --- NEW CODE FOR THIS TASK ---
# Initialize the generated image.
# We start with a clone of the content image. .clone() is crucial to create a new
# tensor that can be modified independently of the original content image.
generated_image = content_image.clone()

# Now, we must tell PyTorch that this is the tensor we want to optimize.
# .requires_grad_(True) is an in-place operation that sets the requires_grad flag.
# This tells the autograd engine to track operations on this tensor so that we
# can compute gradients with respect to its pixels.
generated_image.requires_grad_(True)

print("Generated image created as a clone of the content image.")
print(f"Requires gradients: {generated_image.requires_grad}")

print("Calculating target feature maps for content and style images...")

# Build a single shared feature extractor
feature_extractor = StyleAndContentExtractor().to(device).eval()


import torch

with torch.no_grad():
    # Run once to cache the fixed targets
    target_content_features = feature_extractor(content_image)
    target_style_features   = feature_extractor(style_image)

print("Target feature maps have been calculated and stored.")

# (Optional) verify shapes
print("\n--- Content Image: Target Feature Maps ---")
for layer, f_map in target_content_features.items():
    print(f"  Layer {layer}: Shape {f_map.detach().shape}")

print("\n--- Style Image: Target Feature Maps ---")
for layer, f_map in target_style_features.items():
    print(f"  Layer {layer}: Shape {f_map.detach().shape}")


# --- HIGHLIGHT: NEW CODE FOR THIS TASK ---

# Define the hyperparameters for weighting the content and style losses.
# These values are crucial for balancing the two competing objectives.
#
# alpha: Controls the weight of the content loss. A higher value means the
#        final image will retain more of the content structure.
#
# beta: Controls the weight of the style loss. A higher value means the
#       final image will more closely match the artistic style.
#
# The ratio of beta/alpha is what really matters. A common starting point is a
# ratio in the range of 1e4 to 1e6 to compensate for the smaller magnitude
# of the style loss (MSE of Gram matrices) compared to the content loss
# (MSE of feature maps).

alpha = 1
beta = 1000000 # This is 1e6

print(f"Hyperparameters set: alpha = {alpha}, beta = {beta}")

# --- NEW CODE FOR THIS TASK ---

# Instantiate the optimizer.
# We will use the Adam optimizer, a very effective and popular choice.
#
# The first argument is the most critical: it's a list of the tensors that the
# optimizer is allowed to update. In our case, this is ONLY the `generated_image`.
# This is how we tell the optimizer to modify the image pixels, not the model weights.
# This works because we previously set `generated_image.requires_grad_(True)`.
#
# The `lr` (learning rate) is a hyperparameter that controls how large of a step
# the optimizer takes at each iteration. A value of 0.02 is a good starting point
# for style transfer.
optimizer = optim.Adam([generated_image], lr=0.02)

# --- NEW CODE FOR THIS TASK ---

# Define the number of optimization steps (iterations).
# This is a hyperparameter you can tune. More steps might lead to a more refined
# image but will increase the processing time. 300 is a solid starting point.
num_steps = 300

print(f"Starting the style transfer optimization... This will run for {num_steps} steps.")

# --- HIGHLIGHT: ONE-TIME SETUP BEFORE THE LOOP ---
# Instantiate the content loss function.
content_layer_name = '21'
content_loss_calculator = ContentLoss(target_content_features[content_layer_name]).to(device)


# --- HIGHLIGHT: ONE-TIME SETUP BEFORE THE LOOP ---

# Define the names of the layers we will use for style extraction.
# These correspond to the first conv layer in each of the 5 VGG blocks.
style_layer_names = ['0', '5', '10', '19', '28']

# You can keep equal weights or tweak them
style_weights = {k: 1.0 for k in style_layer_names}

# Create a list of StyleLoss modules, one for each style layer.
# This is a crucial pre-computation step. Each StyleLoss module is initialized
# with the target feature map for its respective layer. This is highly efficient
# as the target Gram matrices are calculated only once.


style_loss_modules = []



# Ensure the 'outputs' directory exists
os.makedirs('outputs', exist_ok=True)


for layer_name in style_layer_names:
    # Get the target feature map for this layer from our pre-calculated dictionary.
    target_feature = target_style_features[layer_name]
    
    # Create the StyleLoss module for this layer.
    style_loss_module = StyleLoss(target_feature).to(device)
    
    # Add it to our list.
    style_loss_modules.append(style_loss_module)

for step in range(num_steps):
    # The body of this loop is where we will implement the core logic.
    # The upcoming tasks will guide you through filling in these steps:
    #
    generated_features = feature_extractor(generated_image)

    # Content loss: pass only generated feature; the target is already in the module
    gen_content_feature = generated_features[content_layer_name]
    content_loss_calculator(gen_content_feature)      # updates .loss
    content_loss = content_loss_calculator.loss


    style_score = 0
    for layer_name, loss_module in zip(style_layer_names, style_loss_modules):
        # Get the feature map of the generated image for the current layer.
        gen_style_feature = generated_features[layer_name]
        
        # Pass this feature map through the corresponding loss module.
        # The module's forward pass computes the Gram matrix for the generated feature,
        # compares it to the pre-computed target Gram matrix, and stores the resulting
        # MSE loss in its `.loss` attribute.
        loss_module(gen_style_feature) # This runs the forward() method
        
        # Retrieve the layer-specific weight.
        weight = style_weights[layer_name]
        
        # Add the weighted loss for this layer to our total style_score.
        style_score += loss_module.loss * weight
    total_loss = alpha * content_loss + beta * style_score
    optimizer.zero_grad()


    total_loss.backward()
    optimizer.step()
    with torch.no_grad():
        generated_image.clamp_(0, 1)
    
    # --- HIGHLIGHT: NEW CODE FOR THIS TASK ---
    if step % 50 == 0:
        print(f"Step [{step}/{num_steps}] | "
              f"Total Loss: {total_loss.item():.4f} | "
              f"Content Loss: {content_loss.item():.4f} | "
              f"Style Loss: {style_score.item():.4f}")


        # --- HIGHLIGHT: NEW CODE FOR THIS TASK ---
        # Save a snapshot of the current generated image.
        
        # We need a detached copy on the CPU for saving.
        # .clone() creates a copy, and .cpu() moves it if it's on a GPU.
        # .detach() severs it from the computation graph.
        img_to_save_tensor = generated_image.clone().cpu().detach()
        
        # Use our 'unloader' utility to convert the tensor to a PIL image.
        image_snapshot = tensor_to_pil(img_to_save_tensor)

        # Create a formatted filename. The :04d part pads the step number with
        # leading zeros (e.g., 0050, 0100), which makes files sort correctly.
        filename = f"output_step_{step:04d}.jpg"
        
        # Construct the full path and save the image.
        # os.path.join is the best practice for creating platform-independent paths.
        save_path = os.path.join('outputs', filename)
        image_snapshot.save(save_path)
        print(f"--- Image saved to {save_path} ---")

# ... (The end of the loop)
    
print("Optimization finished.")
# Don't forget to save the final image as well!
final_img = tensor_to_pil(generated_image.cpu().detach())
final_img.save('outputs/final_stylized_image.jpg')
print("Final image saved to outputs/final_stylized_image.jpg")