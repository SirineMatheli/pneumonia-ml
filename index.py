import gradio as gr
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image

# Charger le modèle
model = load_model('pneumonia_model.keras')
print("Modèle chargé avec succès !")

CLASSES_DICT = {0: "NORMAL", 1: "PNEUMONIA"}

def prepare_image(img):
    if img is None:
        return None
    if img.mode != "RGB":
        img = img.convert("RGB")
    
    target_size = model.input_shape[1:3]
    img = img.resize(target_size)
    
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0

    if len(model.input_shape) == 2:  # modèle Dense
        img_array = img_array.flatten()
    
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

def predict(img):
    if img is None:
        return "Erreur : aucune image reçue"
    
    x = prepare_image(img)
    pred = model.predict(x)[0][0]
    classe_predite = 1 if pred > 0.5 else 0
    return f"Prédiction: {CLASSES_DICT[classe_predite]} (Probabilité: {pred:.2f})"

interface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs="text",
    title="Détection Pneumonie",
    description="Charge une radiographie pulmonaire pour prédire si elle est normale ou atteinte de pneumonie"
)

# Lancer localement
interface.launch(share=False)
