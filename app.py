import torch
from torchvision import transforms
from flask import Flask, request, jsonify
from PIL import Image, UnidentifiedImageError
import numpy as np
import base64
import cv2
import os

app = Flask(__name__)

# ---------------------------
# 1. Model & Categories
# ---------------------------
from torchvision.models.segmentation import deeplabv3_resnet101

CATEGORIES = {
    0: "ground-truth",
    1: "calculus",
    2: "cariess",
    3: "gingivitis",
    4: "hypodontia",
    5: "tooth-discoloration",
    6: "ulcer"
}
num_classes = len(CATEGORIES)

HF_MODEL_URL = "https://huggingface.co/crstiannn/deeplabV3-api/resolve/main/model/deeplabv3_best_epoch29.pth"
MODEL_PATH = "model/deeplabv3_best_epoch29.pth"

# Make sure model folder exists
os.makedirs("model", exist_ok=True)

# Download model if not present locally
if not os.path.exists(MODEL_PATH):
    import requests
    print("Downloading model from Hugging Face...")
    r = requests.get(HF_MODEL_URL)
    with open(MODEL_PATH, "wb") as f:
        f.write(r.content)
    print("Download complete!")

# Load model
model = deeplabv3_resnet101(weights=None, num_classes=num_classes, aux_loss=False)
state_dict = torch.load(MODEL_PATH, map_location="cpu")
model.load_state_dict(state_dict, strict=False)
model.eval()

# ---------------------------
# 1.1 Disease Information (Wikipedia sources)
# ---------------------------
DISEASE_INFO = {
    "calculus": {
        "treatment": (
            "The primary treatment for dental calculus is professional dental cleaning, also known as scaling. "
            "In some cases, root planing may also be necessary to remove hardened deposits below the gumline."
        ),
        "recommendation": (
            "It is strongly recommended to visit your dentist regularly, usually every 6 months, for professional cleanings. "
            "This will help prevent gum disease and maintain overall oral health."
        ),
        "prevention": (
            "Prevention involves maintaining good oral hygiene, including brushing twice a day with fluoride toothpaste. "
            "Daily flossing and using an antiseptic mouthwash can also reduce plaque buildup before it hardens into calculus."
        ),
        "source": "https://en.wikipedia.org/wiki/Calculus_(dental)"
    },
    "cariess": {
        "treatment": (
            "Dental caries are treated by removing the decayed portion of the tooth and restoring it with a filling material. "
            "In advanced cases, crowns, root canal therapy, or even extraction may be required."
        ),
        "recommendation": (
            "If you experience tooth sensitivity or pain, it is recommended to seek dental treatment immediately. "
            "Delaying treatment can allow the decay to progress deeper, making it more complex and costly to repair."
        ),
        "prevention": (
            "Caries prevention includes limiting sugary foods and beverages, as these feed the bacteria that cause decay. "
            "Using fluoride toothpaste, flossing daily, and attending regular dental checkups greatly reduce the risk."
        ),
        "source": "https://en.wikipedia.org/wiki/Dental_caries"
    },
    "gingivitis": {
        "treatment": (
            "The main treatment for gingivitis is professional dental cleaning to remove plaque and tartar buildup. "
            "Improved oral hygiene at home is essential to reverse the condition in its early stages."
        ),
        "recommendation": (
            "Dentists recommend daily brushing and flossing, along with the use of antibacterial mouthwash. "
            "Routine check-ups and cleanings every 6 months will help keep gums healthy."
        ),
        "prevention": (
            "Gingivitis can be prevented by brushing and flossing regularly to remove plaque. "
            "Avoiding tobacco and eating a balanced diet also contributes to gum health."
        ),
        "source": "https://en.wikipedia.org/wiki/Gingivitis"
    },
    "hypodontia": {
        "treatment": (
            "Treatment of hypodontia depends on the severity and may include dental implants, bridges, or orthodontics. "
            "Some patients may also benefit from removable prosthetics to restore function and aesthetics."
        ),
        "recommendation": (
            "It is recommended to consult with an orthodontist or prosthodontist as early as possible. "
            "Early evaluation allows for proper planning and timely intervention during growth stages."
        ),
        "prevention": (
            "Since hypodontia is typically genetic, there is no direct prevention. "
            "However, early diagnosis ensures better long-term outcomes with tailored treatment plans."
        ),
        "source": "https://en.wikipedia.org/wiki/Hypodontia"
    },
    "tooth-discoloration": {
        "treatment": (
            "Treatment may involve professional cleaning, bleaching, or the use of veneers or crowns. "
            "The method depends on whether the discoloration is extrinsic (surface stains) or intrinsic (inside the tooth)."
        ),
        "recommendation": (
            "It is recommended to avoid foods and drinks that stain teeth, such as coffee, tea, and red wine. "
            "Regular dental visits can help manage and treat discoloration effectively."
        ),
        "prevention": (
            "Brushing twice a day, flossing, and using whitening toothpaste can help prevent stains. "
            "Avoiding smoking and practicing good oral hygiene further reduces the risk of discoloration."
        ),
        "source": "https://en.wikipedia.org/wiki/Tooth_discoloration"
    },
    "ulcer": {
        "treatment": (
            "Mouth ulcers are usually treated with topical anesthetics, antimicrobial rinses, or corticosteroid gels. "
            "Most ulcers heal on their own, but persistent or painful ones may need medical evaluation."
        ),
        "recommendation": (
            "It is recommended to avoid spicy, acidic, or abrasive foods that may worsen irritation. "
            "Staying hydrated and using soothing mouth rinses can promote healing and comfort."
        ),
        "prevention": (
            "Prevention includes maintaining good oral hygiene and reducing stress, which can trigger ulcers. "
            "A balanced diet rich in vitamins, especially B12 and iron, also helps lower the risk."
        ),
        "source": "https://en.wikipedia.org/wiki/Mouth_ulcer"
    },
}

# ---------------------------
# 2. Preprocessing
# ---------------------------
transform = transforms.Compose([
    transforms.Resize((256, 256)),  # must match training size
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.0, 0.0, 0.0],
                         std=[1.0, 1.0, 1.0]),
])

# Colormap (BGR for OpenCV)
COLORS = {
    0: (0, 0, 0),        # background
    1: (0, 0, 255),      # calculus
    2: (0, 255, 0),      # cariess
    3: (255, 0, 0),      # gingivitis
    4: (0, 255, 255),    # hypodontia
    5: (255, 0, 255),    # tooth-discoloration
    6: (255, 255, 0),    # ulcer
}

# ---------------------------
# 3. Prediction Endpoint
# ---------------------------
@app.route("/predict", methods=["POST"])
def predict():
    try:
        if "file" not in request.files:
            return jsonify({"error": "No file uploaded"}), 400

        file = request.files["file"]

        # Safe open
        try:
            pil_img = Image.open(file.stream).convert("RGB")
        except UnidentifiedImageError:
            return jsonify({"error": "Invalid or corrupted image file"}), 400

        H, W = pil_img.height, pil_img.width
        input_tensor = transform(pil_img).unsqueeze(0)

        with torch.no_grad():
            output = model(input_tensor)["out"]  # [1, C, H, W]
            probs = torch.softmax(output, dim=1)

            # Average confidence for each class
            avg_conf = probs.mean(dim=(0, 2, 3)).cpu().numpy()
            class_confidences = {
                CATEGORIES[i]: float(avg_conf[i]) for i in range(num_classes)
            }

            # Get predicted mask
            mask = torch.argmax(output.squeeze(), dim=0).cpu().numpy()

            unique_vals = np.unique(mask)
            print("Unique values in mask:", unique_vals)

        # Resize mask back to original size
        mask_resized = cv2.resize(mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        img_cv = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

        # Create overlay image
        overlay = np.zeros((H, W, 3), dtype=np.uint8)
        detections = []

        for cls_id, class_name in CATEGORIES.items():
            if np.any(mask_resized == cls_id):
                # Paint all masks (including ground-truth)
                overlay[mask_resized == cls_id] = COLORS[cls_id]

                # Only add non-background classes to detections
                if cls_id != 0:
                    disease_info = DISEASE_INFO.get(class_name, {})
                    detections.append({
                        "id": cls_id,
                        "class": class_name,
                        "confidence": class_confidences[class_name],
                        "treatment": disease_info.get("treatment", ""),
                        "recommendation": disease_info.get("recommendation", ""),
                        "prevention": disease_info.get("prevention", ""),
                        "source": disease_info.get("source", "")
                    })

        # Sort detections by confidence (highest first)
        detections = sorted(detections, key=lambda x: x["confidence"], reverse=True)

        # Blend overlay with original
        alpha = 0.5
        blended = cv2.addWeighted(img_cv, 1 - alpha, overlay, alpha, 0)

        # Encode blended image to base64
        _, buffer = cv2.imencode(".png", blended)
        result_base64 = base64.b64encode(buffer).decode("utf-8")

        return jsonify({
            "detections": detections,
            "class_confidences": class_confidences,
            "result_image_base64": result_base64
        })

    except Exception as e:
        return jsonify({"error": str(e)})

# ---------------------------
if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 7860))
    app.run(host="0.0.0.0", port=port)


