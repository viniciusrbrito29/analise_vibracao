import numpy as np
import matplotlib.pyplot as plt
import scipy.signal as signal
import scipy.stats as stats
import pandas as pd
from scipy.signal import find_peaks


def aplicar_janela(sinal, t, inicio, fim, tipo_janela="hamming"):
    """
    Aplica um janelamento ao trecho do sinal entre 'inicio' e 'fim' segundos.

    Parâmetros:
    - sinal: array numpy contendo o sinal original.
    - t: array numpy contendo os instantes de tempo correspondentes ao sinal.
    - inicio: tempo inicial do trecho de interesse.
    - fim: tempo final do trecho de interesse.
    - tipo_janela: tipo de janela a ser aplicada (string ou tupla aceita por get_window).

    Retorna:
    - t_w: instantes de tempo do trecho selecionado.
    - sinal_w: sinal janelado.
    - N_w: número de amostras do trecho selecionado.
    - window: vetor da janela aplicada.
    """
    
    # Criando a máscara para selecionar o trecho de interesse
    mask = (t >= inicio) & (t <= fim)
    t_w = t[mask]
    sinal_w = sinal[mask]
    N_w = len(t_w)

    # Lidando com nome alternativo "retangular"
    if tipo_janela == "retangular":
        tipo_janela = "boxcar"

    # Gerando a janela
    window = signal.get_window(tipo_janela, N_w)

    # Aplicando a janela ao sinal
    sinal_w = sinal_w * window

    return t_w, sinal_w, N_w, window

def remover_dc(sinal):
    """Remove a componente DC do sinal."""
    return sinal - np.mean(sinal)

def analise_temporal(sinal):
    """
    Calcula estatísticas básicas de um sinal no domínio do tempo.

    Parâmetros:
    - sinal: array numpy contendo o sinal.

    Retorna:
    - media: valor médio do sinal.
    - rms: valor eficaz centrado (RMS da componente AC).
    - maximo: valor máximo.
    - minimo: valor mínimo.
    - curtose: grau de achatamento.
    - skewness: assimetria.
    """
    
    media = np.mean(sinal)
    rms = np.sqrt(np.mean(np.square(sinal)))
    maximo = np.max(sinal)
    minimo = np.min(sinal)
    curt = stats.kurtosis(sinal)

    return media, rms, maximo, minimo, curt

def calc_fft(sinal, fs):
    """
    Calcula a FFT do sinal real, retornando apenas as frequências positivas.

    Parâmetros:
    - sinal: array numpy contendo o sinal a ser transformado.
    - fs: frequência de amostragem do sinal.

    Retorna:
    - fft_result: Coeficientes da FFT (somente positivos).
    - freqs: Frequências positivas correspondentes.
    - fft_mod: Módulo da FFT (somente positivos).
    - fft_phase: Fase da FFT em radianos (somente positivos).
    """
    
    N = len(sinal)  # Número total de amostras

    # FFT otimizada para sinal real
    fft_result = np.fft.rfft(sinal)
    freqs = np.fft.rfftfreq(N, d=1/fs)

    # Módulo e fase
    fft_mod = np.abs(fft_result)
    fft_phase = np.angle(fft_result)

    return fft_result, freqs, fft_mod, fft_phase
    
def plot_sinal_e_espectro(t, sinal, freqs=None, fft_magnitude=None, fft_phase=None, x_min=None, x_max=None, dcb=0):
    """
    Plota o sinal no tempo e seu espectro de magnitude e fase.

    Parâmetros:
    - t: vetor de tempo.
    - sinal: vetor do sinal original.
    - freqs: vetor de frequências da FFT.
    - fft_magnitude: vetor da magnitude da FFT.
    - fft_phase: vetor da fase da FFT.
    - x_min: limite inferior do eixo de frequência (Hz). Se None, usa automático.
    - x_max: limite superior do eixo de frequência (Hz). Se None, usa automático.
    - dcb: se 1, converte a magnitude em decibéis (20*log10).
    """

    # Valores padrão seguros
    if freqs is None: freqs = np.zeros(100)
    if fft_magnitude is None: fft_magnitude = np.zeros(100)
    if fft_phase is None: fft_phase = fft_phase = np.zeros(len(fft_magnitude))  # Agora com mesmo tamanho da magnitude

    # Converte magnitude para dB se solicitado
    if dcb == 1:
        fft_magnitude /= np.max(fft_magnitude)  # normaliza
        fft_magnitude = 20 * np.log10(np.maximum(fft_magnitude, 1e-12))

    # Criação dos subplots
    fig, axes = plt.subplots(3, 1, figsize=(12, 9))

    # Sinal no Tempo
    axes[0].plot(t, sinal, label="Sinal registrado")
    axes[0].set_title('Sinal no Domínio do Tempo')
    axes[0].set_xlabel('Tempo (s)')
    axes[0].set_ylabel('Amplitude')
    axes[0].grid(True)
    axes[0].legend(loc="upper right")

    # Espectro de Magnitude
    axes[1].plot(freqs, fft_magnitude, label="Magnitude")
    axes[1].set_title('Espectro de Frequência (Magnitude)')
    axes[1].set_xlabel('Frequência (Hz)')
    axes[1].set_ylabel('Magnitude (dB)' if dcb else 'Magnitude')
    if dcb == 1:
        axes[1].set_xscale('log')
    if x_min is not None:
        axes[1].set_xlim(left=x_min)
    if x_max is not None:
        axes[1].set_xlim(right=x_max)
    axes[1].grid(True, which='both')
    axes[1].legend(loc="upper right")

    # Espectro de Fase
    axes[2].plot(freqs, fft_phase, label="Fase", color='r')
    axes[2].set_title('Espectro de Frequência (Fase)')
    axes[2].set_xlabel('Frequência (Hz)')
    axes[2].set_ylabel('Fase (rad)')
    if dcb == 1:
        axes[2].set_xscale('log')
    if x_min is not None:
        axes[2].set_xlim(left=x_min)
    if x_max is not None:
        axes[2].set_xlim(right=x_max)
    axes[2].grid(True, which='both')
    axes[2].legend(loc="upper right")

    plt.tight_layout()
    plt.show()

    return fig, axes

def plot_fft_and_psd(freqs, fft_magnitude, fft_phase, PSD, x_min=None, x_max=None, psd_in_v=False):
    """
    Plota espectros de magnitude, fase e PSD (gravidade).

    Parâmetros:
    - freqs: vetor de frequências (Hz).
    - fft_magnitude: vetor da magnitude da FFT.
    - fft_phase: vetor da fase da FFT (rad).
    - PSD: densidade espectral de potência em g²/Hz.
    - x_min, x_max: limites do eixo de frequência.
    - psd_in_v: se True, plota sqrt(PSD) em g. Se False, plota PSD em g²/Hz.
    """

    PSD_display = np.sqrt(PSD) if psd_in_v else PSD
    psd_label = 'PSD (g)' if psd_in_v else 'PSD (g²/Hz)'

    fig, axes = plt.subplots(3, 1, figsize=(12, 9))

    # Magnitude
    axes[0].plot(freqs, fft_magnitude, label='Magnitude')
    axes[0].set_title('Espectro de Magnitude')
    axes[0].set_xlabel('Frequência (Hz)')
    axes[0].set_ylabel('Magnitude(g*s)')
    axes[0].grid(True)
    axes[0].legend()

    # Fase
    axes[1].plot(freqs, fft_phase, label='Fase', color='r')
    axes[1].set_title('Espectro de Fase')
    axes[1].set_xlabel('Frequência (Hz)')
    axes[1].set_ylabel('Fase (rad)')
    axes[1].grid(True)
    axes[1].legend()

    # PSD
    axes[2].plot(freqs, PSD_display, label='PSD', color='g')
    axes[2].set_title('Densidade Espectral de Potência')
    axes[2].set_xlabel('Frequência (Hz)')
    axes[2].set_ylabel(psd_label)
    axes[2].grid(True)
    axes[2].legend()

    # Limites de frequência
    for ax in axes:
        if x_min is not None:
            ax.set_xlim(left=x_min)
        if x_max is not None:
            ax.set_xlim(right=x_max)

    plt.tight_layout()
    plt.show()
    return fig, axes


def calc_mag_norm(sinal, fft_mod, freqs, esc = 0):
    """
    Normaliza a magnitude da FFT pela área total e, opcionalmente, escala pelo valor RMS do sinal.

    Parâmetros:
    - sinal: array numpy contendo o sinal original.
    - fft_mod: módulo da FFT.
    - freqs: frequências correspondentes à FFT.
    - esc: se 1, escala a magnitude normalizada pelo valor RMS do sinal. Padrão é 0 (sem escalonamento).

    Retorna:
    - fft_mag_esc: magnitude normalizada (e escalonada, se esc=1).
    - Area_L1: área da magnitude normalizada (útil para análise comparativa).
    - Area_Total: área total da magnitude original da FFT.
    """

    # Calcula o valor RMS do sinal
    rms_value = np.sqrt(np.mean(sinal**2))

    # Normaliza a FFT pela área total
    Area_Total = np.trapezoid(fft_mod, freqs)  # Integral pela regra do trapézio
    fft_mag_norm = fft_mod/ Area_Total  # Normalização pela área
    Area_L1 = np.trapezoid(fft_mag_norm, freqs)  # Integral pela regra do trapézio
    
    # Escalonamento da magnitude normalizada
    if esc == 1:
        fft_mag_esc = fft_mag_norm * rms_value
    else:
        fft_mag_esc = fft_mag_norm

    return fft_mag_esc, Area_L1, Area_Total



    # Valores padrão seguros
    if freqs is None: freqs = np.zeros(100)
    if fft_magnitude is None: fft_magnitude = np.zeros(100)
    if fft_phase is None: fft_phase = np.zeros(100)

    # Define o limite superior do eixo x, se não for passado
    if x_max is None:
         x_max = max(freqs)

    # Converte magnitude para dB se solicitado
    if dcb == 1:
        fft_magnitude = 20 * np.log10(fft_magnitude + 1e-12)  # evita log(0)

    # Máscara para espectro unilateral (positivo até x_max)
    mask = (freqs >= 0) & (freqs <= x_max)

    freqs_plot = freqs[mask]
    fft_magnitude_plot = fft_magnitude[mask]
    fft_phase_plot = fft_phase[mask]

    # Função auxiliar para evitar erro de xlim
    def safe_xlim(axis, data):
        if len(data) > 1 and min(data) != max(data):
            axis.set_xlim([min(data), max(data)])
        elif len(data) > 0:
            v = data[0]
            axis.set_xlim([v - 1, v + 1])  # margem para visualização

    # Criação dos subplots
    fig, axes = plt.subplots(3, 1, figsize=(12, 9))

    # Sinal no Tempo
    axes[0].plot(t, sinal, label="Sinal registrado")
    axes[0].set_title('Sinal no Domínio do Tempo')
    axes[0].set_xlabel('Tempo (s)')
    axes[0].set_ylabel('Amplitude')
    axes[0].grid(True)
    axes[0].legend(loc="upper right")

    # Espectro de Magnitude
    axes[1].plot(freqs_plot, fft_magnitude_plot, label="Magnitude")
    axes[1].set_title('Espectro de Frequência (Magnitude)')
    axes[1].set_xlabel('Frequência (Hz)')
    axes[1].set_ylabel('Magnitude (dB)' if dcb else 'Magnitude')
    if dcb == 1:
        axes[1].set_xscale('log')  # Escala log no eixo X apenas se dcb = 1
    safe_xlim(axes[1], freqs_plot)
    axes[1].grid(True, which='both')
    axes[1].legend(loc="upper right")

    # Espectro de Fase
    axes[2].plot(freqs_plot, fft_phase_plot, label="Fase", color='r')
    axes[2].set_title('Espectro de Frequência (Fase)')
    axes[2].set_xlabel('Frequência (Hz)')
    axes[2].set_ylabel('Fase (rad)')
    if dcb == 1:
        axes[2].set_xscale('log')  # Escala log no eixo X apenas se dcb = 1
    safe_xlim(axes[2], freqs_plot)
    axes[2].grid(True, which='both')
    axes[2].legend(loc="upper right")

    plt.tight_layout()
    plt.show()

    return fig, axes

def Threshold_FFT_Filter(fft_mag, fft_phase, limiar):
    """
    Aplica um filtro digital por máscara no espectro da FFT, removendo componentes abaixo de um limiar.
    
    Parâmetros:
        fft_result (numpy.ndarray): Espectro de frequência que será filtrada.
        fft_mag (numpy.ndarray): Magnitude do espectro de frequência.
        fft_phase (numpy.ndarray): Fase do espectro de frequência.
        limiar (float): Valor limite para filtrar os componentes de baixa magnitude.
    
    Retorna:
        fft_mag_clean (numpy.ndarray): Magnitude filtrada.
        fft_phase_clean (numpy.ndarray): Fase filtrada.
        mascara (numpy.ndarray): Máscara booleana aplicada.
    """
    # Criar a máscara para filtrar os componentes abaixo do limiar
    mascara = fft_mag > limiar

    # Aplicar a máscara
    fft_mag_clean = fft_mag * mascara
    fft_phase_clean = fft_phase * mascara

    return fft_mag_clean, fft_phase_clean

def moving_average(signal, t, window_size):
    """
    Calcula a média móvel de um sinal usando convolução.

    Parâmetros:
        signal (np.ndarray): Array unidimensional contendo os dados do sinal.
        t (np.ndarray): Array unidimensional contendo os dados do t.
        window_size (int): Tamanho da janela de média móvel.

    Retorna:
        sinal_m: Array com a média móvel do sinal.
        t_m: Array com a média móvel do tempo do sinal.
    """
    # Cria a janela com pesos iguais, cuja soma é 1
    window = np.ones(window_size) / window_size
    # Aplica a convolução para calcular a média móvel

    sinal_m = np.convolve(signal, window, mode='valid')
    t_m = np.convolve(t, window, mode='valid')

    return sinal_m, t_m 

def moving_rms(signal, t, window_size):

    """
    Calcula a média móvel de um sinal usando convolução.

    Parâmetros:
        data (np.ndarray): Array unidimensional contendo os dados do sinal.
        t (np.ndarray): Array unidimensional contendo os dados do t.
        window_size (int): Tamanho da janela de média móvel.

    Retorna:
        sinal_m: Array com a média móvel do sinal.
        t_m: Array com a média móvel do tempo do sinal.
    """

    # Eleva o sinal ao quadrado
    squared = signal ** 2

    # Cria um kernel para a média (média simples dos quadrados)
    window = np.ones(window_size) / window_size
    
    # a raiz quadrada da média dos quadrados (RMS) (Convolução para calcular a média dos quadrados em cada janela)
    sinal = np.sqrt(np.convolve(squared, window, mode='valid'))
    
    t_m = np.convolve(t, window, mode='valid')

    return sinal, t_m   

def moving_derivate(signal, t, window_size=5):

    """
    Calcula a variação móvel de um sinal usando convolução.

    Parâmetros:
        signal (np.ndarray): Array unidimensional contendo os dados do sinal.
        t (np.ndarray): Array unidimensional contendo os dados do t.
        window_size (int): Tamanho da janela de média móvel.

    Retorna:
        sinal: Array com a média móvel do sinal.
        t_f: Array com a média móvel do tempo do sinal.
    """

    # Certifica que a janela tem tamanho ímpar
    if window_size % 2 == 0:
        raise ValueError("window_size deve ser ímpar para ter um centro definido.")
    
    half_window = (window_size - 1) // 2
    
    # Criação do kernel: média dos valores à direita - média dos valores à esquerda
    kernel = np.zeros(window_size)
    # Atribui pesos negativos para a metade esquerda
    kernel[:half_window] = -1/half_window
    # Atribui pesos positivos para a metade direita
    kernel[half_window+1:] = 1/half_window
    # O valor central permanece zero
    
    # Aplica a convolução no sinal
    sinal = np.convolve(signal, kernel, mode='valid')

    novo_tamanho = len(sinal)
    
    # Reduz o tamanho de vetor2 para o mesmo tamanho de vetor1_modificado
    t_f = t[:novo_tamanho]
    
    return sinal, t_f

def butter_lowpass_filter(sinal,t, fs, frequencia_corte=0.5,ordem = 3):
    """
    Aplica um filtro Butterworth de baixa passagem em um sinal.

    Parâmetros:
      sinal : array_like
          O sinal de entrada a ser filtrado.
      frequencia_corte : float, opcional
      ordem : int, opcional
          Ordem do filtro (padrão: 3).
      

    Retorna:
      sinal_filtrado : array_like
          O sinal filtrado.
    """
    nyq = 0.5 * fs

    normal_cutoff = frequencia_corte / nyq  # Frequência de corte normalizada

    # Projeto do filtro Butterworth
    b, a = signal.butter(ordem, normal_cutoff, btype='low', analog=False)
    
    # Aplicação do filtro utilizando filtfilt para minimizar a defasagem
    sinal_filtrado = signal.filtfilt(b, a, sinal)
    
    return sinal_filtrado, t

def butter_bandpass_filter(sinal,t, fs, lowcut, highcut, order = 3):
    """
    Aplica um filtro passa-banda Butterworth a um sinal.

    Parâmetros:
        sinal (numpy.ndarray): Array contendo o sinal de entrada a ser filtrado.
        fs (int ou float): Frequência de amostragem em Hz.
        lowcut (int ou float): Frequência de corte inferior em Hz.
        highcut (int ou float): Frequência de corte superior em Hz.
        order (int): Ordem do filtro Butterworth.

    Retorna:
        numpy.ndarray: Sinal filtrado.
    """
    nyq = 0.5 * fs  # Frequência de Nyquist
    low = lowcut / nyq  # Normalização da frequência de corte inferior
    high = highcut / nyq  # Normalização da frequência de corte superior
    b, a = signal.butter(order, [low, high], btype='band')  # Projeto do filtro Butterworth
    filtered_signal = signal.filtfilt(b, a, sinal)  # Aplicação do filtro

    return filtered_signal, t

def butter_highpass_filter(sinal, t, fs, cutoff, order=3):
    """
    Aplica um filtro Butterworth passa-alta em um sinal.

    Parâmetros:
    signal : array-like
        Sinal de entrada que será filtrado.
    fs : float
        Frequência de amostragem do sinal (em Hz).
    cutoff : float
        Frequência de corte do filtro passa-alta (em Hz).
    order : int, opcional
        Ordem do filtro Butterworth (padrão é 5).

    Retorna:
    y : array-like
        Sinal filtrado.
    """
    nyq = 0.5 * fs  # Frequência de Nyquist
    normal_cutoff = cutoff / nyq  # Frequência de corte normalizada
    b, a = signal.butter(order, normal_cutoff, btype='high', analog=False)  # Coeficientes do filtro
    sinal_filtrado = signal.filtfilt(b, a, sinal)  # Aplicação do filtro
    return sinal_filtrado, t

def plot_xyz_time(
    t,
    x, y, z,
    x_min=None, x_max=None,           # limites no eixo do tempo (s)
    units="g",                        # unidade do eixo Y
    title=None,
    sharey=True,                      # mesmo range de Y nos 3 gráficos
    colors=("blue", "red", "green"),  # cores para X, Y, Z
    show_mean=False                   # desenha linha média por canal
):
    """
    Plota os três sinais no TEMPO (t em segundos, eixos em 'units', tipicamente 'g').

    Parâmetros:
    - t: vetor de tempo (s), comum aos três canais.
    - x, y, z: sinais nos eixos X, Y, Z (mesmo tamanho de t), em 'units' (ex.: g).
    - x_min, x_max: limites do eixo do tempo em segundos.
    - units: rótulo do eixo Y (ex.: 'g').
    - title: título opcional do conjunto de gráficos.
    - sharey: se True, compartilha a escala Y entre os subplots.
    - colors: tupla de cores para X, Y, Z.
    - show_mean: se True, traça linha horizontal na média de cada canal.
    """
    x = np.asarray(x); y = np.asarray(y); z = np.asarray(z)
    t = np.asarray(t)

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    if title:
        fig.suptitle(title)

    labels = ["X", "Y", "Z"]
    data   = [x, y, z]

    for ax, sig, lab, c in zip(axes, data, labels, colors):
        ax.plot(t, sig, label=lab, color=c, linewidth=1.0)
        ax.set_ylabel(f"{units}")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="best")
        if show_mean:
            m = np.nanmean(sig)
            ax.axhline(m, linestyle=":", linewidth=1.0)

    axes[-1].set_xlabel("Tempo (s)")

    # Limites de tempo
    if x_min is not None or x_max is not None:
        axes[-1].set_xlim(left=x_min if x_min is not None else None,
                          right=x_max if x_max is not None else None)

    # Compartilhar escala Y (opcional)
    if sharey:
        ymin = min(np.nanmin(d) for d in data)
        ymax = max(np.nanmax(d) for d in data)
        pad = 0.05 * (ymax - ymin if ymax > ymin else 1.0)
        for ax in axes:
            ax.set_ylim(ymin - pad, ymax + pad)

    plt.tight_layout()
    plt.show()
    return fig, axes

def plot_xyz_mag(
    freqs,
    mag_x, mag_y, mag_z,
    mode="fft",            # 'fft' ou 'psd'
    x_min=None, x_max=None,
    psd_in_v=False,        # só vale para mode='psd': True => ASD (sqrt)
    units="g",             # rótulo de unidade base (ex.: 'g')
    title=None
):
    """
    Plota magnitude para três sinais (X, Y, Z) já fornecidos como vetores
    de frequência e magnitude. Não plota fase.

    Parâmetros:
    - freqs: vetor de frequências (Hz), comum aos três eixos.
    - mag_x, mag_y, mag_z: vetores de magnitude (mesmo tamanho de freqs).
        * Se mode='fft': magnitude da FFT (ex.: g*s ou unidade que você usa).
        * Se mode='psd': PSD em units^2/Hz (ex.: g^2/Hz). Se psd_in_v=True,
          será convertido p/ ASD (sqrt).
    - mode: 'fft' ou 'psd'.
    - psd_in_v: (apenas 'psd') se True, plota ASD (sqrt(PSD)).
    - x_min, x_max: limites no eixo de frequência (Hz).
    - units: unidade base para rótulos ('g', 'm/s^2', etc.).
    - title: título opcional do gráfico.
     Exemplos   
        # FFT (apenas magnitude), focando até 300 Hz
        plot_xyz_mag(freqs, mag_x_fft, mag_y_fft, mag_z_fft,
                    mode="fft", x_min=0, x_max=300, units="g")

        # PSD em g²/Hz
        plot_xyz_mag(freqs, psd_x, psd_y, psd_z,
                    mode="psd", psd_in_v=False, x_min=0, x_max=300, units="g")

        # ASD (g/√Hz), raiz da PSD
        plot_xyz_mag(freqs, psd_x, psd_y, psd_z,
                    mode="psd", psd_in_v=True, x_min=0, x_max=300, units="g")


    """
    mode = mode.lower()
    if mode not in ("fft", "psd"):
        raise ValueError("mode deve ser 'fft' ou 'psd'.")

    # Pré-processa rótulos e, se necessário, transforma PSD -> ASD
    if mode == "fft":
        y_label = f"Magnitudes (FFT)"
        if units:
            y_label += f" ({units}·s)"  # ajuste conforme sua convenção
        disp_x, disp_y, disp_z = mag_x, mag_y, mag_z
        default_title = "Espectro de Magnitude (FFT)"
    else:
        if psd_in_v:
            # ASD
            disp_x = np.sqrt(np.asarray(mag_x))
            disp_y = np.sqrt(np.asarray(mag_y))
            disp_z = np.sqrt(np.asarray(mag_z))
            u = f"{units}/√Hz" if units else "1/√Hz"
            y_label = f"ASD ({u})"
            default_title = "Densidade Espectral de Amplitude (ASD)"
        else:
            # PSD
            disp_x, disp_y, disp_z = mag_x, mag_y, mag_z
            u = f"{units}²/Hz" if units else "1/Hz"
            y_label = f"PSD ({u})"
            default_title = "Densidade Espectral de Potência (PSD)"

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    fig.suptitle(title or default_title)

    # X
    axes[0].plot(freqs, disp_x, label="X", color="blue")
    axes[0].set_ylabel(y_label)
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(loc="best")

    # Y
    axes[1].plot(freqs, disp_y, label="Y", color="red")
    axes[1].set_ylabel(y_label)
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(loc="best")

    # Z
    axes[2].plot(freqs, disp_z, label="Z", color="green")
    axes[2].set_ylabel(y_label)
    axes[2].set_xlabel("Frequência (Hz)")
    axes[2].grid(True, linestyle="--", alpha=0.4)
    axes[2].legend(loc="best")

    # Limites de frequência
    if x_min is not None or x_max is not None:
        axes[-1].set_xlim(left=x_min if x_min is not None else None,
                          right=x_max if x_max is not None else None)

    plt.tight_layout()
    plt.show()
    return fig, axes

import numpy as np
import matplotlib.pyplot as plt

def plot_xyz_mag_unico(
    freqs,
    mag_x, mag_y, mag_z,
    mode="fft",            # 'fft' ou 'psd'
    x_min=None, x_max=None,
    psd_in_v=False,        # só vale para mode='psd'
    units="g",             # rótulo da unidade
    title=None
):
    """
    Plota X, Y, Z no mesmo gráfico (único eixo Y).
    """

    mode = mode.lower()
    if mode not in ("fft", "psd"):
        raise ValueError("mode deve ser 'fft' ou 'psd'.")

    # Pré-processamento
    if mode == "fft":
        y_label = "Magnitude (FFT)"
        if units:
            y_label += f" ({units}·s)"
        disp_x, disp_y, disp_z = mag_x, mag_y, mag_z
        default_title = "Espectro de Magnitude (FFT)"
    else:
        if psd_in_v:
            # ASD
            disp_x = np.sqrt(np.asarray(mag_x))
            disp_y = np.sqrt(np.asarray(mag_y))
            disp_z = np.sqrt(np.asarray(mag_z))
            u = f"{units}/√Hz" if units else "1/√Hz"
            y_label = f"ASD ({u})"
            default_title = "Densidade Espectral de Amplitude (ASD)"
        else:
            # PSD
            disp_x, disp_y, disp_z = mag_x, mag_y, mag_z
            u = f"{units}²/Hz" if units else "1/Hz"
            y_label = f"PSD ({u})"
            default_title = "Densidade Espectral de Potência (PSD)"

    # Criação do gráfico único
    plt.figure(figsize=(12, 6))
    plt.plot(freqs, disp_x, label="X", color="blue")
    plt.plot(freqs, disp_y, label="Y", color="red")
    plt.plot(freqs, disp_z, label="Z", color="green")

    plt.title(title or default_title)
    plt.xlabel("Frequência (Hz)")
    plt.ylabel(y_label)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(fontsize=14, markerscale=2, handlelength=3, handleheight=2)

    # Limites
    if x_min is not None or x_max is not None:
        plt.xlim(left=x_min if x_min is not None else None,
                 right=x_max if x_max is not None else None)

    plt.tight_layout()
    plt.show()


def salvar_tabela_estatisticas(stats_x, stats_y, stats_z,
                                      fname='Analise_Temporal_XYZ.png',
                                      dpi=300):
    """
    Gera uma imagem de tabela no formato:
        TÍTULO (centralizado)
           x        y        z
      média   ...    ...     ...
      rms     ...    ...     ...
      máximo  ...    ...     ...
      mínimo  ...    ...     ...
      curtose ...    ...     ...
    """
    titulo = fname.rsplit('.', 1)[0]  # título = nome do arquivo sem extensão

    # DataFrame base
    linhas = ['média', 'rms', 'máximo', 'mínimo', 'curtose']
    df = pd.DataFrame({'x': stats_x, 'y': stats_y, 'z': stats_z}, index=linhas)
    df_fmt = df.map(lambda v: f'{v:.4f}')

    # Construção do conteúdo da tabela
    col_labels = [''] + df_fmt.columns.tolist()     # coluna vazia p/ rótulos das linhas
    cell_text = [[row] + df_fmt.loc[row].tolist() for row in df_fmt.index]

    # Figura
    fig_w = 6
    fig_h = 2.2 + 0.45*len(linhas)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_title(titulo, fontsize=12, fontweight='bold', pad=10)
    ax.axis('off')

    # Tabela
    table = ax.table(cellText=cell_text,
                     colLabels=col_labels,
                     loc='center',
                     cellLoc='center',
                     edges='closed')

    # Estilo
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.2)

    # Cabeçalho em negrito
    for c in range(len(col_labels)):
        table[(0, c)].set_text_props(fontweight='bold')

    # Coluna de métricas em negrito e alinhada à esquerda
    for r in range(len(linhas)):
        cell = table[(r+1, 0)]
        cell.set_text_props(fontweight='bold', ha='left')
        cell.PAD = 0.2

    # Engrossar borda externa
    for (r, c), cell in table.get_celld().items():
        if r == 0 or r == len(linhas) or c == 0 or c == len(col_labels)-1:
            cell.set_linewidth(1.5)

    plt.savefig(fname, dpi=dpi, bbox_inches='tight', pad_inches=0.25)
    plt.close(fig)
    return fname


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    if n == 0:
        raise ValueError("Vetor nulo.")
    return v / n

def _axis_vec(tag: str) -> np.ndarray:
    """'+X','-X','+Y','-Y','+Z','-Z' -> vetor canônico."""
    base = {'X': np.array([1., 0., 0.]),
            'Y': np.array([0., 1., 0.]),
            'Z': np.array([0., 0., 1.])}
    s = 1 if tag[0] == '+' else -1
    return s * base[tag[1].upper()]

def _K_from_axis(axis: np.ndarray) -> np.ndarray:
    """Matriz cruzada de um eixo unitário."""
    x, y, z = _unit(axis)
    return np.array([[ 0., -z,  y],
                     [ z,  0., -x],
                     [-y,  x,  0.]])

def _rotvec_to_vec(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Matriz de rotação que leva o vetor 'a' para o vetor 'b'.
    Usa Rodrigues correto (com eixo unitário).
    """
    a = _unit(a); b = _unit(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))          # cos(theta)
    if np.allclose(v, 0):
        # paralelos (0°) ou opostos (180°)
        if c > 0:
            return np.eye(3)
        # escolher eixo ⟂ a para 180°
        aux = np.array([1.,0.,0.]) if abs(a[0]) < 0.9 else np.array([0.,1.,0.])
        k = np.cross(a, aux); K = _K_from_axis(k)
        return np.eye(3) + 2 * (K @ K)   # rotação de π
    s = np.linalg.norm(v)                 # sin(theta)
    k = v / s
    K = _K_from_axis(k)
    # Rodrigues com eixo unitário: R = I + K*sin + K^2*(1-cos)
    return np.eye(3) + K * s + (K @ K) * (1.0 - c)

def _rot_about(axis: np.ndarray, ang_rad: float) -> np.ndarray:
    """Rotação de ângulo 'ang_rad' em torno de 'axis' (qualquer direção)."""
    K = _K_from_axis(axis)
    c, s = np.cos(ang_rad), np.sin(ang_rad)
    return np.eye(3) + K * s + (K @ K) * (1.0 - c)

# ===================== 1) calcula R =====================

def calcular_R(
    g_local: np.ndarray,
    gravity_target: str = '-Y',
    eixo_local: str | None = None,      # 'x'|'y'|'z'  (opcional)
    eixo_global: str | None = None,     # '+X','-X','+Y','-Y','+Z','-Z' (opcional)
    snap_90: bool = True,
) -> np.ndarray:
    """
    Retorna R (3x3) tal que v_global = R @ v_local.

    - g_local: vetor da gravidade medido parado no frame do sensor.
    - gravity_target: eixo global em que a gravidade deve cair ('+Y' ou '-Y').
    - eixo_local / eixo_global (opcionais): se fornecidos, resolvem o 'yaw'
      alinhando esse eixo do sensor ao eixo global indicado.
        Ex.: eixo_local='x', eixo_global='+X'
    - snap_90: se True, o yaw é quantizado em múltiplos de 90° (robusto ao ruído).
    """
    # 1) corrigir tilt: g_local -> gravity_target
    y_tgt = _axis_vec(gravity_target)
    R1 = _rotvec_to_vec(g_local, y_tgt)

    # 2) (opcional) corrigir yaw: alinhar eixo_local -> eixo_global
    if eixo_local is not None and eixo_global is not None:
        e_loc = {'x': np.array([1.,0.,0.]),
                 'y': np.array([0.,1.,0.]),
                 'z': np.array([0.,0.,1.])}[eixo_local.lower()]
        e1 = R1 @ e_loc             # eixo após remover tilt
        tgt = _axis_vec(eixo_global)

        # Se o alvo é ±Y, yaw não importa
        if np.allclose(abs(tgt[1]), 1.0):
            phi = 0.0
        else:
            # azimute atual do eixo no plano XZ
            theta = np.arctan2(e1[2], e1[0])
            # azimute alvo (±X/±Z)
            target = {'+X': 0.0, '-X': np.pi,
                      '+Z': 0.5*np.pi, '-Z': -0.5*np.pi}[eixo_global]
            phi = target - theta
            if snap_90:
                phi = np.deg2rad(90.0 * round(np.rad2deg(phi) / 90.0))

        R_yaw = _rot_about(y_tgt, phi)  # yaw em torno do eixo da gravidade
        R = R_yaw @ R1
    else:
        R = R1

    # sanidade: garantir rotação própria
    detR = np.linalg.det(R)
    if not (0.98 < detR < 1.02):
        raise RuntimeError(f"Determinante de R fora do esperado ({detR:.4f}). Revise entradas.")
    return R

# ===================== 2) aplica R =====================

def transformar(V_local: np.ndarray, R: np.ndarray) -> np.ndarray:
    """
    Aplica R. Aceita vetor (3,) ou lote (N,3).
    Retorna v_global = R @ v_local  (ou V @ R^T para N×3).
    """
    V = np.asarray(V_local, float)
    return (R @ V) if V.ndim == 1 else (V @ R.T)

def tabela_picos_xyz(
    f, Px, Py, Pz,
    height=None, prominence=None, distance=None, width=None,
    top_n=None, decimais_freq=3
):
    """
    Retorna um DataFrame com todos os picos encontrados nos eixos X, Y, Z.
    Linhas = frequências dos picos (Hz); colunas = 'X','Y','Z' com os valores espectrais.
    - f, Px, Py, Pz: 1D arrays do mesmo tamanho.
    - height, prominence, distance, width: parâmetros de scipy.signal.find_peaks.
    - top_n: se definido, mantém apenas os top_n picos (maiores) por eixo.
    - decimais_freq: quantas casas decimais mostrar na coluna de frequência (apenas display).
    """
    def _pick(peaks_idx, P):
        if peaks_idx.size == 0:
            return peaks_idx
        if top_n is None or peaks_idx.size <= top_n:
            return peaks_idx
        # pega os top_n por amplitude do próprio eixo
        order = np.argsort(P[peaks_idx])[-top_n:]
        return np.sort(peaks_idx[order])

    # picos por eixo
    ix, _ = find_peaks(Px, height=height, prominence=prominence, distance=distance, width=width)
    iy, _ = find_peaks(Py, height=height, prominence=prominence, distance=distance, width=width)
    iz, _ = find_peaks(Pz, height=height, prominence=prominence, distance=distance, width=width)

    ix, iy, iz = _pick(ix, Px), _pick(iy, Py), _pick(iz, Pz)

    # união dos índices de pico (mesma malha de f para os três eixos)
    idx_union = np.unique(np.concatenate([ix, iy, iz]))
    if idx_union.size == 0:
        return pd.DataFrame(columns=["freq_Hz","X","Y","Z"])

    # monta a tabela
    freq = f[idx_union]
    df = pd.DataFrame({
        "freq_Hz": np.round(freq, decimais_freq),
        "X": np.full(idx_union.size, np.nan),
        "Y": np.full(idx_union.size, np.nan),
        "Z": np.full(idx_union.size, np.nan)
    })

    # preenche apenas onde houve pico naquele eixo
    set_ix, set_iy, set_iz = set(ix.tolist()), set(iy.tolist()), set(iz.tolist())
    for k, i in enumerate(idx_union):
        if i in set_ix: df.iat[k, df.columns.get_loc("X")] = Px[i]
        if i in set_iy: df.iat[k, df.columns.get_loc("Y")] = Py[i]
        if i in set_iz: df.iat[k, df.columns.get_loc("Z")] = Pz[i]

    # ordena por frequência (já vem ordenado, mas por garantia)
    return df.sort_values("freq_Hz").reset_index(drop=True)

def tempo_decaimento_auto(x, fs, N, ruido_max, frac_corte=0.01):
    """
    Detecta início e fim do transiente com base em um nível de ruído informado
    e calcula o tempo de decaimento (t_fim - t_ini) usando o RMS deslizante Ψs(t).
    """
    x = np.asarray(x)
    n = len(x)
    t = np.arange(n) / fs

    # --- 1. Calcular RMS deslizante Ψs ---
    psi_s = np.sqrt(np.convolve(x**2, np.ones(N)/N, mode='valid'))
    desloc = (N - 1) / (2 * fs)
    t_rms = np.arange(len(psi_s)) / fs + desloc
    t_rms -= t_rms[0]  # força início em zero

    # --- 2. Detectar início da excitação ---
    acima_ruido = np.where(psi_s > ruido_max)[0]
    if len(acima_ruido) == 0:
        return np.nan, np.nan, np.nan, psi_s, t_rms, np.nan, np.nan

    idx_ini_rms = acima_ruido[0]
    t_ini_rms = t_rms[idx_ini_rms]
    idx_ini = int(round(t_ini_rms * fs))
    idx_ini = min(idx_ini, len(t) - 1)
    t_ini = t[idx_ini]

    # --- 3. Determinar pico e limite ---
    if idx_ini < len(x) - 1:
        pico = np.max(x[idx_ini:])
    else:
        pico = np.max(x)

    base_rms = np.median(psi_s[int(0.8 * len(psi_s)):])
    limite = base_rms + frac_corte * (pico - base_rms)

    # --- 4. Procurar o ponto em que Ψs cai abaixo do limite ---
    idx_ini_rms = np.searchsorted(t_rms, max(t_ini, t_rms[0]))
    mask = psi_s[idx_ini_rms:] <= limite

    if np.any(mask):
        idx_corte_rel = np.argmax(mask)
        idx_corte = idx_corte_rel + idx_ini_rms
        t_fim = t_rms[idx_corte]
    else:
        t_fim = np.nan

    # --- 5. Duração total ---
    if np.isnan(t_fim) or t_fim < t_ini:
        duracao = np.nan
    else:
        duracao = t_fim - t_ini

    return t_ini, t_fim, duracao, psi_s, t_rms, limite, pico


def plot_xyz_time_rms_decay(
    t, x, y, z,
    fs, N,
    resultados_x=None,
    resultados_y=None,
    resultados_z=None,
    units="g",
    title=None,
    colors=("blue", "red", "green"),
):
    """
    Plota X, Y, Z com linha RMS deslizante (centralizada) e marcações
    de início, fim e limite de decaimento conforme resultados da função
    tempo_decaimento_auto().

    Parâmetros:
    - t: vetor de tempo (s)
    - x, y, z: sinais dos eixos
    - fs, N: freq. amostragem e janela RMS
    - resultados_x/y/z: tuplas retornadas por tempo_decaimento_auto()
    - units: unidade do eixo Y
    - title: título opcional
    """

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    if title:
        fig.suptitle(title)

    canais = [('eixo X', x, resultados_x, colors[0]),
              ('eixo Y', y, resultados_y, colors[1]),
              ('eixo Z', z, resultados_z, colors[2])]

    for ax, (lab, sig, res, cor) in zip(axes, canais):
        ax.plot(t, sig, color=cor, linewidth=1.0, alpha=0.5, label=f'{lab}')

        if res is not None:
            t_ini, t_fim, duracao, psi_s, t_rms, limite, pico = res

            # Linha RMS
            ax.plot(t_rms, psi_s, 'k', linewidth=1.5, label='RMS')

            # Linhas verticais de início e fim
            ax.axvline(t_ini, color='orange', linestyle=':', linewidth=1.2, label='Início')
            if not np.isnan(t_fim):
                ax.axvline(t_fim, color='purple', linestyle=':', linewidth=1.2, label='Fim')

        ax.set_ylabel(units)
        ax.legend(loc='upper right')
        ax.grid(True, linestyle='--', alpha=0.4)

    axes[-1].set_xlabel('Tempo (s)')
    plt.tight_layout()
    plt.show()

    return fig, axes
