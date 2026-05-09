import pandas as pd
import numpy as np
import pywt
from sklearn.decomposition import FastICA
from scipy.signal import butter, filtfilt
from scipy.stats import kurtosis

def bandpass(data, lowcut, highcut, fs, order=5):
    nyq = 0.5 * fs
    b, a = butter(order, [lowcut/nyq, highcut/nyq], btype='band')
    return filtfilt(b, a, data)

def wavelet_denoise(data, wavelet='db4', level=5):
    coeffs = pywt.wavedec(data, wavelet, level=level)
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    uthresh = sigma * np.sqrt(2 * np.log(len(data)))
    denoised_coeffs = [pywt.threshold(c, uthresh, mode='soft') if i > 0 else c for i, c in enumerate(coeffs)]
    return pywt.waverec(denoised_coeffs, wavelet)[:len(data)]

def preprocess_excel(file_path):
    all_sheets = pd.read_excel(file_path, sheet_name=None)
    fs = 500  # Sampling frequency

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

    return cleaned_sheets  # return dictionary of sheets
