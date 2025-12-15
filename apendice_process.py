
import numpy as np
import bibsisf as bs
from scipy import signal
import matplotlib.pyplot as plt

#################################### INFORMAÇÕES PARA ARQUIVOS    ########################################################################

## IMPORTAÇÃO DE DADOS .CSV
#caminho = 'dia3\dados_6canais_1500Hz_2025-08-30_16-01-34R.csv'
caminho = 'dia3\dados_6canais_1500Hz_2025-08-30_12-24-14R.csv' 
palavra = "offoff"

#### Recorte de tempo###########
tr_inicio = 0
tr_fim =  30
nomearquivo1= f"{palavra}-sensor1-AT.png"
nomearquivo2= f"{palavra}-sensor2-AT.png"

dados = np.genfromtxt(caminho, delimiter=';', skip_header=1) # MEU_SINAL.CSV POSSUI 3 VARIAVEIS, tempo, AI0 e AI1

fs = 1500  # Taxa de amostragem (Hz)
convg = 0


### seleção de plots
plot_time = 2 # faz plot de todo o sinal amostrado
analise_sinais = 1 # faz análise do sinal
rdc = 1 # escolhe remover dc
plot_sinalr = 0  # plota sinal recortado
status_t = 0 # gera tabela de informações temporal# 
dec = 0
plot_fft = 0 # plota fft
plot_psd = 1 # plota psd
plot_csd = 0
plot_coh = 0
lm = 0.85

################## configurações psd ############################
df = 0.5 # resolução em hz
rate = 0.5 # taxa % de overlap

n = 1 # numero de picos
h = 1e-4                   
d = 3

#### eixo de frequencia PSD/FFT
Xmin= 0 
Xmax = 700
#nomearquivo= '28-38'

################################################################################################################################################

if convg == 0:


    sinalXg1 = dados[:, 1]
    sinalYg1 = dados[:, 2] # 
    sinalZg1 = dados[:,3] # 

    sinalXg2 = dados[:, 4]
    sinalYg2 = dados[:, 5] # 
    sinalZg2 = dados[:,6] # 
    
    N = len(sinalXg1) # tamanho do vetor t
    t = np.arange(N) / fs

else: #### CASO SEJA NECESSARIO CONVERTER OS DADOS BRUTOS, NO GERAL JA SERA CONVERTIDO

    # Se quiser separar em duas variáveis (tempo e sinal):
    X1 = dados[:, 1]
    Y1 = dados[:, 2] # 
    Z1 = dados[:,3] # 

    X2 = dados[:, 1]
    Y2 = dados[:, 2] # 
    Z2 = dados[:,3] # 


    N = len(X1) # tamanho do vetor t
    t = np.arange(N) / fs

    # Sensibilidades (V/g)
    sensibilidade1 = 0.6091  
    sensibilidade2 = 0.6149  

    # Sensor 1 -- remoção do offset (0g)
    sinalX1 = X1 - 1.4888  
    sinalY1 = Y1 - 1.6017  
    sinalZ1 = Z1 - 1.2276  

    # Sensor 2 -- remoção do offset (0g)
    sinalX2 = X2 - 1.5215  
    sinalY2 = Y2 - 1.6537  
    sinalZ2 = Z2 - 1.3098  
   
    sinalXg1 = sinalX1/sensibilidade1 # conversão de volts para g
    sinalYg1 = sinalY1/sensibilidade1 # conversão de volts para g
    sinalZg1 = sinalZ1/sensibilidade1 # conversão de volts para g
    sinalXg2 = sinalX2/sensibilidade2 # conversão de volts para g
    sinalYg2 = sinalY2/sensibilidade2 # conversão de volts para g
    sinalZg2 = sinalZ2/sensibilidade2 # conversão de volts para g

if plot_time == 1:

    #bs.plot_sinal_e_espectro(t, X, t, Y,Z); ## Plots
    #bs.plot_sinal_e_espectro(t, sinalX, t, sinalY,sinalZ); ## Plots
    #bs.plot_sinal_e_espectro(t, sinalXg, t, sinalYg,sinalZg); ## Plots

    #bs.plot_xyz_time(t, X, Y, Z, units="g",title="Análise temporal XYZ", show_mean=True)
    bs.plot_xyz_time(t, sinalXg1, sinalYg1, sinalZg1, units="g",title="Análise temporal XYZ1", show_mean=True)
    bs.plot_xyz_time(t, sinalXg2, sinalYg2, sinalZg2, units="g",title="Análise temporal XYZ2", show_mean=True)

################################################################################################################################################################################################################################################################################################
if analise_sinais == 1:


    if rdc == 1:

        sinalXg1=bs.remover_dc(sinalXg1)
        sinalYg1=bs.remover_dc(sinalYg1)
        sinalZg1=bs.remover_dc(sinalZg1)
        sinalXg2=bs.remover_dc(sinalXg2)
        sinalYg2=bs.remover_dc(sinalYg2)
        sinalZg2=bs.remover_dc(sinalZg2)

    # Análise em frequencia de sinais brutos 1
    t_r, sinal_rX1, N_r, window_r = bs.aplicar_janela(sinalXg1, t, tr_inicio, tr_fim, "retangular")
    _, sinal_rY1, _ , _ = bs.aplicar_janela(sinalYg1, t, tr_inicio, tr_fim, "retangular")
    _, sinal_rZ1, _, _ = bs.aplicar_janela(sinalZg1, t, tr_inicio, tr_fim, "retangular")

    # Análise em frequencia de sinais brutos 2
    t_r, sinal_rX2, N_r, window_r = bs.aplicar_janela(sinalXg2, t, tr_inicio, tr_fim, "retangular")
    _, sinal_rY2, _ , _ = bs.aplicar_janela(sinalYg2, t, tr_inicio, tr_fim, "retangular")
    _, sinal_rZ2, _, _ = bs.aplicar_janela(sinalZg2, t, tr_inicio, tr_fim, "retangular")


    if plot_time > 1:
        bs.plot_xyz_time(t, sinalXg1, sinalYg1, sinalZg1, units="g",title="Análise temporal XYZ1", show_mean=True)
        bs.plot_xyz_time(t, sinalXg2, sinalYg2, sinalZg2, units="g",title="Análise temporal XYZ2", show_mean=True)

    if plot_sinalr == 1:
        
        t_corrigido = np.arange(len(sinal_rX1)) / fs

        bs.plot_xyz_time(t_corrigido, sinal_rX1, sinal_rY1, sinal_rZ1, units="g",title="Registro de aceleração do Sensor 1", show_mean=True)
        bs.plot_xyz_time(t_corrigido, sinal_rX2, sinal_rY2, sinal_rZ2, units="g",title="Registro de aceleração do Sensor 2", show_mean=True)

    if status_t == 1:
        ### Analise temporal 1

        stats_x1 = bs.analise_temporal(sinal_rX1)  # deve retornar (media, rms, max, min, curtose)
        stats_y1 = bs.analise_temporal(sinal_rY1)
        stats_z1 = bs.analise_temporal(sinal_rZ1)

        stats_x2 = bs.analise_temporal(sinal_rX2)  # deve retornar (media, rms, max, min, curtose)
        stats_y2 = bs.analise_temporal(sinal_rY2)
        stats_z2 = bs.analise_temporal(sinal_rZ2)

        arquivo = bs.salvar_tabela_estatisticas(stats_x1, stats_y1, stats_z1, fname=nomearquivo1)
        arquivo = bs.salvar_tabela_estatisticas(stats_x2, stats_y2, stats_z2, fname=nomearquivo2)
        print("Tabela salva em:")
        #print("Média: {:.4f}\nRMS: {:.4f}\nMáximo: {:.4f}\nMínimo: {:.4f}\nCurtose: {:.4f}".format(*bs.analise_temporal(sinal_rX)))
        #print("Média: {:.4f}\nRMS: {:.4f}\nMáximo: {:.4f}\nMínimo: {:.4f}\nCurtose: {:.4f}".format(*bs.analise_temporal(sinal_rY)))
        #print("Média: {:.4f}\nRMS: {:.4f}\nMáximo: {:.4f}\nMínimo: {:.4f}\nCurtose: {:.4f}".format(*bs.analise_temporal(sinal_rZ)))

    if dec == 1:
        # --- Calcular vetor de tempo (comum aos dois sensores) ---
        t_corrigido = np.arange(len(sinal_rX1)) / fs
        rm=0.04
        # --- SENSOR 1 -----------------------------------------------------
        res_x1 = bs.tempo_decaimento_auto(sinal_rX1, fs=1500, N=10, ruido_max=rm, frac_corte=0.01)
        res_y1 = bs.tempo_decaimento_auto(sinal_rY1, fs=1500, N=10, ruido_max=rm, frac_corte=0.01)
        res_z1 = bs.tempo_decaimento_auto(sinal_rZ1, fs=1500, N=10, ruido_max=rm, frac_corte=0.01)

        # Plotar tudo junto (sensor 1)
        bs.plot_xyz_time_rms_decay(
            t_corrigido,
            sinal_rX1, sinal_rY1, sinal_rZ1,
            fs=1500,
            N=8,
            resultados_x=res_x1,
            resultados_y=res_y1,
            resultados_z=res_z1,
            title="Sensor 1 "
        )

        # --- SENSOR 2 -----------------------------------------------------
        res_x2 = bs.tempo_decaimento_auto(sinal_rX2, fs=1500, N=10, ruido_max=rm, frac_corte=0.01)
        res_y2 = bs.tempo_decaimento_auto(sinal_rY2, fs=1500, N=10, ruido_max=rm, frac_corte=0.01)
        res_z2 = bs.tempo_decaimento_auto(sinal_rZ2, fs=1500, N=10, ruido_max=rm, frac_corte=0.01)

        # Plotar tudo junto (sensor 2)
        bs.plot_xyz_time_rms_decay(
            t_corrigido,
            sinal_rX2, sinal_rY2, sinal_rZ2,
            fs=1500,
            N=8,
            resultados_x=res_x2,
            resultados_y=res_y2,
            resultados_z=res_z2,
            title="Sensor 2 "
        )

        print("\n=== SENSOR 1 ===")
        for eixo, r in zip(["X", "Y", "Z"], [res_x1, res_y1, res_z1]):
            (t_ini, t_fim, duracao, psi_s, t_rms, limite, pico) = r
            print(f"Eixo {eixo}: Pico = {pico:.3f}, Duração = {duracao:.3f}s")

        print("\n=== SENSOR 2 ===")
        for eixo, r in zip(["X", "Y", "Z"], [res_x2, res_y2, res_z2]):
            (t_ini, t_fim, duracao, psi_s, t_rms, limite, pico) = r
            print(f"Eixo {eixo}: Pico = {pico:.3f}, Duração = {duracao:.3f}s")

    # Gerando FFT 
    if plot_fft == 1:
        

        _, freqs, fft_modX1, _ = bs.calc_fft(sinal_rX1,fs) # FFT
        _, _, fft_modY1, _ = bs.calc_fft(sinal_rY1,fs) # FFT
        _, _, fft_modZ1, _ = bs.calc_fft(sinal_rZ1,fs) # FFT

        _, freqs, fft_modX2, _ = bs.calc_fft(sinal_rX2,fs) # FFT
        _, _, fft_modY2, _ = bs.calc_fft(sinal_rY2,fs) # FFT
        _, _, fft_modZ2, _ = bs.calc_fft(sinal_rZ2,fs) # FFT

        bs.plot_xyz_mag_unico(freqs, fft_modX1, fft_modY1, fft_modZ1, mode="fft", x_min=Xmin, x_max=Xmax, units="g", title="FFT Sensor 1"); ## Plots
        bs.plot_xyz_mag_unico(freqs, fft_modX2, fft_modY2, fft_modZ2, mode="fft", x_min=Xmin, x_max=Xmax, units="g", title="FFT Sensor 2"); ## Plots

    nperseg =  int(round(fs/df))      #  amostras por segmento
    noverlap = int(rate* nperseg)
    nfft = nperseg    

    K= (N-noverlap)/(nperseg-noverlap)

    print("K:",K )


    # Gerando  PSD
    if plot_psd ==1:


        f, Px1 = signal.welch(sinal_rX1, fs=fs, window='hann', nperseg=nperseg, noverlap=noverlap, nfft=nfft, detrend='constant',scaling='spectrum')
        _, Py1 = signal.welch(sinal_rY1, fs=fs, window='hann', nperseg=nperseg, noverlap=noverlap, nfft=nfft, detrend='constant',scaling='spectrum')
        _, Pz1 = signal.welch(sinal_rZ1, fs=fs, window='hann', nperseg=nperseg, noverlap=noverlap, nfft=nfft, detrend='constant',scaling='spectrum')
        _, Px2 = signal.welch(sinal_rX2, fs=fs, window='hann', nperseg=nperseg, noverlap=noverlap, nfft=nfft, detrend='constant',scaling='spectrum')
        _, Py2 = signal.welch(sinal_rY2, fs=fs, window='hann', nperseg=nperseg, noverlap=noverlap, nfft=nfft, detrend='constant',scaling='spectrum')
        _, Pz2 = signal.welch(sinal_rZ2, fs=fs, window='hann', nperseg=nperseg, noverlap=noverlap, nfft=nfft, detrend='constant',scaling='spectrum')

        bs.plot_xyz_mag_unico(f, Px1, Py1, Pz1, mode="psd", x_min=Xmin, x_max=Xmax, units="g", title="PSD Sensor 1"); ## Plots
        bs.plot_xyz_mag_unico(f, Px2, Py2, Pz2, mode="psd", x_min=Xmin, x_max=Xmax, units="g", title="PSD Sensor 2"); ## Plots

        ##### verificação de picos
        if n == True:

            # gerar as tabelas (ajuste os parâmetros se quiser)
            df_picos_s1 = bs.tabela_picos_xyz(f, Px1, Py1, Pz1, height=h, distance=d, decimais_freq=2)
            df_picos_s2 = bs.tabela_picos_xyz(f, Px2, Py2, Pz2, height=h, distance=d, decimais_freq=2)

            # salvar em CSV usando ';' como separador (sem imprimir nada)
            df_picos_s1.to_csv(f"picos_s1-{palavra}.csv", sep=';', index=False, encoding="utf-8", na_rep='', float_format="%.6f")
            df_picos_s2.to_csv(f"picos_s2-{palavra}.csv", sep=';', index=False, encoding="utf-8", na_rep='', float_format="%.6f")

    if plot_csd == 1:

        fcsd, Pxx1 = signal.csd(sinal_rX1, sinal_rX2, fs=fs, window='hann', nperseg=nperseg, noverlap=noverlap, return_onesided=True)
        _, Pyy1 = signal.csd(sinal_rY1, sinal_rY1, fs=fs, window='hann', nperseg=nperseg, noverlap=noverlap, return_onesided=True)
        _, Pzz1 = signal.csd(sinal_rZ1, sinal_rZ2, fs=fs, window='hann', nperseg=nperseg, noverlap=noverlap, return_onesided=True)
        bs.plot_xyz_mag_unico(fcsd, np.abs(Pxx1), np.abs(Pyy1), np.abs(Pzz1), mode="psd", x_min=Xmin, x_max=Xmax, units="g", title="CSD")
        
    if plot_coh == 1:
        fcoh, CohX = signal.coherence(
            sinal_rX1, sinal_rX2,
            fs=fs, window='hann', nperseg=nperseg, noverlap=noverlap
        )
        _, CohY = signal.coherence(
            sinal_rY1, sinal_rY2,
            fs=fs, window='hann', nperseg=nperseg, noverlap=noverlap
        )
        _, CohZ = signal.coherence(
            sinal_rZ1, sinal_rZ2,
            fs=fs, window='hann', nperseg=nperseg, noverlap=noverlap
        )
        CohX,_= bs.Threshold_FFT_Filter(CohX, _, limiar=lm)
        CohY,_= bs.Threshold_FFT_Filter(CohY, _, limiar=lm)
        CohZ,_= bs.Threshold_FFT_Filter(CohZ, _, limiar=lm)


        bs.plot_xyz_mag_unico(fcoh, CohX, CohY, CohZ, mode="psd", x_min=Xmin, x_max=Xmax, units="g", title="Coh")
        
