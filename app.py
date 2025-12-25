from flask import Flask, request, render_template
import torch
import torch.nn as nn
import numpy as np
import os
import pickle

# --- 1. MODEL SINIFI (Zorunlu) ---
class Autoencoder(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 16)
        )
        self.decoder = nn.Sequential(
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, input_dim)
        )
    
    def forward(self, x):
        return self.decoder(self.encoder(x))

# --- 2. FLASK AYARLARI ---
app = Flask(__name__)

# Dosya yolları
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'model.pkl')
SCALER_PATH = os.path.join(BASE_DIR, 'scaler.pkl')

# Modeli Yükle
print("Model yükleniyor...")
try:
    # weights_only=False, pickle güvenliği uyarısını geçmek için
    model = torch.load(MODEL_PATH, map_location=torch.device('cpu'), weights_only=False)
    model.eval()
    print("Model başarıyla yüklendi!")
except Exception as e:
    print(f"HATA: Model yüklenemedi. {e}")

# Scaler'ı Yükle
try:
    with open(SCALER_PATH, 'rb') as f:
        scaler = pickle.load(f)
    print("Scaler başarıyla yüklendi.")
except:
    scaler = None
    print("UYARI: Scaler.pkl bulunamadı veya yüklenemedi. Ham veri kullanılacak.")

# EŞİK DEĞER (Threshold)
# Eğitim sonucunda bulunan değer : 0.623133
THRESHOLD = 0.623133

# --- 3. WEB SAYFASI ROTALARI ---

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # 1. VERİLERİ AL
        v_features = []
        for i in range(1, 29):
            val = request.form.get(f'V{i}')
            if val is None:
                return render_template('index.html', prediction_text=f"Hata: V{i} eksik.", css_class="danger")
            v_features.append(float(val))

        amount = float(request.form.get('Amount'))
        hour = float(request.form.get('Hour'))

        # 2. MODEL İÇİN HAZIRLA
        # Sıralama: V1...V28, Amount, Hour (train.py ile aynı olmalı)
        final_features = v_features + [amount, hour] 
        features_array = np.array(final_features).reshape(1, -1)
        
        if scaler:
            features_array = scaler.transform(features_array)
        
        input_tensor = torch.FloatTensor(features_array)
        
        # 3. TAHMİN YAP
        with torch.no_grad():
            reconstructed = model(input_tensor)
            
        mse_loss = np.mean((input_tensor.numpy() - reconstructed.numpy())**2)
        
        # --- YENİ EKLENEN KISIM: YÜZDELİK RİSK HESABI ---
        # Mantık: Eğer hata = Threshold ise Risk %50'dir.
        # Hata Threshold'un 2 katıysa Risk %100'dür.
        risk_percentage = (mse_loss / (THRESHOLD * 2)) * 100
        
        # Riski 0 ile 100 arasına sabitle (Clipping)
        if risk_percentage > 100: risk_percentage = 100
        if risk_percentage < 0: risk_percentage = 0
        
        # Karar Ver
        if mse_loss > THRESHOLD:
            prediction_text = "DİKKAT! Yüksek Sahtecilik Şüphesi"
            css_class = "danger"
        else:
            prediction_text = "İşlem Güvenli Görünüyor"
            css_class = "success"

        # HTML'e "risk_score" ve "raw_score" gönderiyoruz
        return render_template('index.html', 
                             prediction_text=prediction_text, 
                             css_class=css_class,
                             risk_score=round(risk_percentage, 2), # Yüzdelik (Örn: 85.50)
                             raw_score=round(mse_loss, 4))         # Gerçek Skor (Örn: 4.6660)

    except Exception as e:
        return render_template('index.html', prediction_text=f"Bir hata oluştu: {str(e)}", css_class="danger")

if __name__ == "__main__":
    app.run(debug=True, port=5000)
