import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, ifft, fftfreq

# 1. DEFINIÇÃO DO SINAL (onda quadrada)
duracao = 1.0          # segundos
fs_amostragem = 100    # taxa de amostragem
t = np.linspace(0, duracao, int(fs_amostragem * duracao), endpoint=False)

# Onda quadrada (valores +1 e -1)
frequencia = 5  # Hz
sinal = np.sign(np.sin(2 * np.pi * frequencia * t))

# 2. TRANSFORMADA DE FOURIER (FFT)
N = len(sinal)
frequencias = fftfreq(N, 1/fs_amostragem)[:N//2]
fft_resultado = fft(sinal)
espectro = 2.0/N * np.abs(fft_resultado[0:N//2])

# 3. RECONSTRUÇÃO (IFFT)
sinal_reconstruido = ifft(fft_resultado)

# --- PLOTAGEM ---
plt.figure(figsize=(12, 10))

# Gráfico 1: Sinal original (digital)
plt.subplot(3, 1, 1)
plt.stem(t, sinal, basefmt=" ")
plt.title("1. Sinal Digital (Onda Quadrada)")
plt.xlabel("Tempo (s)")
plt.ylabel("Amplitude")

# Gráfico 2: Espectro de frequência
plt.subplot(3, 1, 2)
plt.plot(frequencias, espectro)
plt.title("2. Espectro de Frequência (FFT)")
plt.xlabel("Frequência (Hz)")
plt.ylabel("Magnitude")
plt.grid()

# Gráfico 3: Reconstrução
plt.subplot(3, 1, 3)
plt.plot(t, sinal_reconstruido.real, label='Reconstruído')
plt.scatter(t, sinal, color='red', label='Original')
plt.title("3. Sinal Reconstruído")
plt.xlabel("Tempo (s)")
plt.ylabel("Amplitude")
plt.legend()

plt.tight_layout()
plt.show()
