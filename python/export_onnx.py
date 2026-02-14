import os
from optimum.onnxruntime import ORTModelForSeq2SeqLM
from transformers import AutoTokenizer

model_id = "t5-small"

# Get the project root directory (parent of the python/ folder)
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)

# Create the model directory path inside the project root
model_dir = os.path.join(project_root, "model")

# Create the model directory if it doesn't exist
os.makedirs(model_dir, exist_ok=True)

print(f"Project root: {project_root}")
print(f"Model will be saved to: {model_dir}")

print("Loading model...")
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = ORTModelForSeq2SeqLM.from_pretrained(model_id, export=True)

print(f"Saving ONNX model to {model_dir}...")
model.save_pretrained(model_dir)
tokenizer.save_pretrained(model_dir)

print(f"Done! Model saved to: {model_dir}")
print(f"Full path to model.onnx: {os.path.join(model_dir, 'model.onnx')}")
