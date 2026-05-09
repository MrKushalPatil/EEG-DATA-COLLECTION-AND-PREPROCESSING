from flask import Flask, render_template, request, send_file, redirect, url_for
import pandas as pd
import numpy as np
import pywt
from sklearn.decomposition import FastICA
from scipy.signal import butter, filtfilt
from scipy.stats import kurtosis
import os
import tempfile
import zipfile

app = Flask(__name__)

# ---- Preprocessing Functions ---- #
def bandpass(data, lowcut, highcut, fs, order=5):
    nyq = 0.5 * fs
    b, a = butter(order, [lowcut / nyq, highcut / nyq], btype='band')
    return filtfilt(b, a, data)

def wavelet_denoise(data, wavelet='db4', level=5):
    coeffs = pywt.wavedec(data, wavelet, level=level)
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    uthresh = sigma * np.sqrt(2 * np.log(len(data)))
    denoised_coeffs = [pywt.threshold(c, uthresh, mode='soft') if i > 0 else c for i, c in enumerate(coeffs)]
    return pywt.waverec(denoised_coeffs, wavelet)[:len(data)]

def preprocess(file_stream):
    all_sheets = pd.read_excel(file_stream, sheet_name=None)
    fs = 500
    cleaned_sheets = {}

    for sheet_name, df in all_sheets.items():
        timestamp_col = df.columns[0]
        timestamps = df[timestamp_col].reset_index(drop=True)
        df_numeric = df.iloc[:, 1:].apply(pd.to_numeric, errors='coerce').dropna(axis=1, how='all')
        eeg_data = np.nan_to_num(df_numeric.values.T)

        filtered_data = np.array([bandpass(chan, 1, 40, fs) for chan in eeg_data])
        denoised_data = np.array([wavelet_denoise(chan) for chan in filtered_data])

        ica = FastICA(n_components=min(denoised_data.shape), random_state=42)
        sources = ica.fit_transform(denoised_data.T)
        kurt_vals = kurtosis(sources)
        artifact_indices = [i for i, k in enumerate(kurt_vals) if k > 10]
        for idx in artifact_indices:
            sources[:, idx] = 0

        cleaned = ica.inverse_transform(sources).T
        cleaned_df = pd.DataFrame(cleaned.T, columns=df_numeric.columns)
        cleaned_df.insert(0, timestamp_col, timestamps[:len(cleaned_df)])
        cleaned_sheets[sheet_name] = cleaned_df

    return cleaned_sheets

# ---- Flask Routes ---- #
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload():
    try:
        files = request.files.getlist('eeg_files')
        if not files or all(f.filename == '' for f in files):
            return "No files uploaded", 400

        output_dir = tempfile.mkdtemp()
        zip_path = os.path.join(tempfile.gettempdir(), "processed_eeg_files.zip")

        with zipfile.ZipFile(zip_path, 'w') as zipf:
            for file in files:
                cleaned_sheets = preprocess(file)
                output_file = os.path.join(output_dir, file.filename)
                with pd.ExcelWriter(output_file, engine='xlsxwriter') as writer:
                    for sheet_name, df in cleaned_sheets.items():
                        df.to_excel(writer, sheet_name=sheet_name, index=False)
                zipf.write(output_file, arcname=file.filename)

        return render_template('success.html', download_link=url_for('download_file', path=os.path.basename(zip_path)))

    except Exception as e:
        return f"Error: {e}", 500

@app.route('/download/<path:path>')
def download_file(path):
    full_path = os.path.join(tempfile.gettempdir(), path)
    return send_file(full_path, as_attachment=True)

if __name__ == '__main__':
    app.run(debug=True)
