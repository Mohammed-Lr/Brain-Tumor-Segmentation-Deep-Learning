# Quick Start Guide

Get up and running with brain tumor segmentation in 5 minutes!

## 🚀 For Inference Only (Using Pre-trained Models)

If you just want to use the pre-trained models for predictions:

### 1. Clone the Repository
```bash
git clone https://github.com/Mohammed-Lr/Brain-Tumor-Segmentation-Deep-Learning.git
cd BRATS
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Web Application
```bash
python app.py
```

### 4. Open Browser
Navigate to [http://127.0.0.1:5000](http://127.0.0.1:5000)

### 5. Upload and Predict
- Upload an MRI scan (`.npy`, `.nii`, `.nii.gz`, or `.dcm` format)
- View the segmentation results

**That's it!** The pre-trained models are already included in the repository.

---

## 🎓 For Training (Full Setup)

If you want to train your own models:

### 1. Clone and Install
```bash
git clone https://github.com/Mohammed-Lr/Brain-Tumor-Segmentation-Deep-Learning.git
cd BRATS
pip install -r requirements.txt
```

### 2. Download BraTS 2020 Dataset
- Register at [BraTS Challenge Website](http://braintumorsegmentation.org/)
- Download training data
- Extract to `BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData/`

### 3. Preprocess the Data
```bash
python Code/dataloadingandprocess/232_brats2020_get_data_ready.py
```

This will:
- Process all MRI modalities
- Create train/validation splits (75%/25%)
- Save processed files in `input_data_128/` directory

### 4. Train the Model
```bash
python Code/training/234_train_brats2020_V5.0.py
```

**Note**: Training requires a GPU and takes 24-48 hours for 100 epochs.

### 5. Use Your Trained Model
Edit `app.py` to use your model:
```python
MODEL_PATH = 'models/your_trained_model.hdf5'
```

---

## 📝 Command Line Prediction

For quick predictions without the web interface:

```python
import numpy as np
from tensorflow.keras.models import load_model

# Load model
model = load_model('models/brats_3d.hdf5', compile=False)

# Load your image (must be 128x128x128x3)
img = np.load('path/to/your/image.npy')
img_input = np.expand_dims(img, axis=0)

# Predict
prediction = model.predict(img_input)
prediction_mask = np.argmax(prediction, axis=4)[0]

# Save or visualize
np.save('prediction.npy', prediction_mask)
```

---

## 🐛 Troubleshooting

### Import Errors
```bash
# If you get TensorFlow errors
pip install tensorflow==2.11.0

# If segmentation-models-3D is missing
pip install segmentation-models-3D
```

### Memory Issues
- Reduce batch size in `config.py`: `BATCH_SIZE = 1`
- Use a machine with more RAM (16GB+ recommended)

### GPU Not Detected
```python
# Check GPU availability
import tensorflow as tf
print("GPUs Available:", tf.config.list_physical_devices('GPU'))
```

### File Format Issues
Make sure your input files:
- Are valid NIfTI (`.nii`, `.nii.gz`) or NumPy (`.npy`) files
- Have correct dimensions (or will be automatically resized)
- Are single MRI scans (not combined volumes)

---

## 📚 Next Steps

- Read the full [README.md](README.md) for detailed documentation
- Check [DATASET.md](DATASET.md) for dataset preparation details
- Review model architectures in `Code/modeldefinition/`
- Experiment with different models and hyperparameters

## 💡 Tips

1. **Start with the web app** - It's the easiest way to test predictions
2. **Use pre-trained models first** - No need to train unless you have new data
3. **Check your GPU** - Training without GPU is not practical
4. **Validate your data** - Ensure input images are properly preprocessed

**Happy Segmenting! 🧠**