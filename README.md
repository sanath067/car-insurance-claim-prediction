# Car Insurance Claim Prediction

**Live demo:** https://car-insurance-claim-prediction-7nwr.onrender.com (the first visit may be slow while the app wakes up)

## Overview
This project predicts whether a customer is likely to make a car insurance claim using machine learning. It includes data preprocessing, model training, performance evaluation, and a simple web interface for making predictions.

## Features
- Data preprocessing and cleaning
- Machine learning model for claim prediction
- Trained model saved using Joblib
- User-friendly web interface
- Model performance evaluation with confusion matrix

## Technologies Used
- Python
- Flask
- Pandas
- NumPy
- Scikit-learn
- Joblib
- HTML

## Project Structure

├── app.py  
├── model.py  
├── Car_Insurance_claim.csv  
├── templates/index.html  
├── artifacts/ (trained model files)  
├── render.yaml (deployment settings)  
├── requirements.txt  
├── confusion_matrix.png  
└── sampledataset.py

## Installation

1. Clone the repository.
2. Install the required packages:

```bash
pip install -r requirements.txt
```

3. Run the application:

```bash
python app.py
```

4. Open http://127.0.0.1:5000 in your browser.

The trained model is included. To retrain it, run `python model.py`.

## Deployment

The app runs in production with:

```bash
gunicorn app:app
```

`render.yaml` contains the settings for deploying to Render.

## Results
The model predicts whether a customer is likely to file a car insurance claim based on the input details. Performance was evaluated using a confusion matrix.

## Future Improvements
- Improve prediction accuracy using advanced ML models.
- Add more features for better predictions.
- Deploy the application on a cloud platform.
- Enhance the user interface.

## Author
**Sanath Shetty**
