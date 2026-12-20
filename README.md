# 🌿 AI Plant Disease Recognition System

An AI-powered web application that identifies plant diseases from leaf images using **Convolutional Neural Networks (CNN)** and Deep Learning. The application provides disease predictions and useful information through an interactive Streamlit interface.

## 📌 Project Overview

Plant diseases can reduce crop quality and agricultural productivity. Identifying diseases at an early stage helps farmers take appropriate action.

This project uses a trained CNN model to classify plant leaf images into different disease categories and display the predicted results.

## ✨ Features

- Upload a plant leaf image for disease detection.
- Predict plant disease using a trained CNN model.
- Supports **38 different plant disease classes**.
- Displays the top 3 prediction results.
- Shows prediction confidence.
- Provides disease-related information.
- Interactive web interface built using Streamlit.
- Maintains prediction history.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| TensorFlow | Deep learning framework |
| Keras | CNN model development |
| Streamlit | Web application interface |
| NumPy | Numerical operations |
| Pillow (PIL) | Image processing |
| PlantVillage Dataset | Training image dataset |

## 🧠 Model Details

- **Model:** Convolutional Neural Network (CNN)
- **Learning Type:** Supervised Learning
- **Task:** Image Classification
- **Dataset:** PlantVillage
- **Number of Classes:** 38
- **Framework:** TensorFlow / Keras

The CNN model learns visual patterns from plant leaf images and uses these patterns to classify the uploaded image.

## 📂 Project Structure

```text
plant-disease-app/
│
├── payal2.py
├── trained_model.h5
├── training_hist.json
├── Leaf-spot.jpg
├── Test_Plant_Disease.ipynb
├── Train_plant_disease.ipynb
├── .gitignore
├── .gitattributes
└── README.md
```

## ⚙️ Installation and Setup

**1. Clone the repository**

```bash
git clone https://github.com/payal3109/plant-disease-app.git
```

**2. Navigate to the project directory**

```bash
cd plant-disease-app
```

**3. Create a virtual environment**

```bash
python -m venv venv
```

**4. Activate the environment (Windows)**

```bash
venv\Scripts\activate
```

**5. Install required libraries**

```bash
pip install streamlit tensorflow numpy pillow
```

**6. Run the application**

```bash
streamlit run payal2.py
```

The application will open in your browser.

## 📊 Dataset

This project uses the PlantVillage dataset, which contains images of healthy and diseased plant leaves.

The dataset is used to train the CNN model for plant disease classification.

## 🚀 Future Improvements

- Improve model accuracy and generalization.
- Add more plant disease categories.
- Deploy the application online.
- Add multilingual support.
- Provide more detailed disease prevention recommendations.

## 👩‍💻 Author

**Payal Saini**

- GitHub: [payal3109](https://github.com/payal3109)
- Project: [AI Plant Disease Recognition](https://github.com/payal3109/plant-disease-app)

---

⭐ If you find this project useful, consider giving it a star!
