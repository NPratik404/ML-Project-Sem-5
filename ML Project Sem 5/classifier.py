import pandas as pd
import numpy as np
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import joblib, os

class DiseaseClassifier:
    def __init__(self, model_file='disease_classifier_model.pkl', data_file='disease_symptoms_dataset.csv'):
        self.model_file = model_file
        self.data_file = data_file
        self.model = GaussianNB()
        self.encoder = LabelEncoder()
        self.features = []
        self.is_trained = False

    def load_data(self):
        if not os.path.exists(self.data_file):
            print(f"❌ Dataset {self.data_file} not found.")
            return False
        self.data = pd.read_csv(self.data_file)
        print(f"✅ Loaded dataset: {len(self.data)} samples")
        return True

    def prepare_data(self):
        self.features = [c for c in self.data.columns if c != 'diagnosis']
        X = self.data[self.features]
        y = self.encoder.fit_transform(self.data['diagnosis'])
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        return True

    def train(self):
        self.model.fit(self.X_train, self.y_train)
        y_pred = self.model.predict(self.X_test)
        print(f"✅ Trained! Accuracy: {accuracy_score(self.y_test, y_pred):.2f}")

        # Fix for class mismatch issue
        labels = np.unique(self.y_test)
        target_names = self.encoder.inverse_transform(labels)
        print(classification_report(self.y_test, y_pred, labels=labels, target_names=target_names))

        self.is_trained = True
        self.save_model()

    def save_model(self):
        joblib.dump({'model': self.model, 'encoder': self.encoder, 'features': self.features}, self.model_file)
        print(f"💾 Model saved to {self.model_file}")

    def load_model(self):
        if not os.path.exists(self.model_file):
            print("⚠️  Model file not found, retraining...")
            return False
        try:
            data = joblib.load(self.model_file)
            self.model, self.encoder, self.features = data['model'], data['encoder'], data['features']
            self.is_trained = True
            print(f"✅ Loaded model from {self.model_file}")
            return True
        except Exception:
            print("⚠️  Model file has incompatible structure, retraining...")
            return False

    def predict(self, symptoms):
        if not self.is_trained:
            print("❌ Model not trained yet.")
            return None, 0.0
        x = np.array([symptoms.get(f, 0) for f in self.features]).reshape(1, -1)
        pred = self.model.predict(x)[0]
        prob = self.model.predict_proba(x)[0]
        disease = self.encoder.inverse_transform([pred])[0]
        confidence = round(max(prob) * 100, 2)
        return disease, confidence

# --- Global instance ---
clf = DiseaseClassifier()

def initialize():
    """Load model if available, otherwise train a new one"""
    if not clf.load_model():
        if clf.load_data():
            clf.prepare_data()
            clf.train()

def predict_disease(symptoms):
    return clf.predict(symptoms)

def get_symptoms():
    return clf.features

def get_diseases():
    return clf.encoder.classes_.tolist() if clf.is_trained else []

# --- Auto initialize on import ---
if __name__ == "__main__":
    print("Initializing Disease Classifier...")
    initialize()
    print("✅ Classifier ready!")
else:
    initialize()
