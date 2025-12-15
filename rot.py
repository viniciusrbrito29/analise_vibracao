
import numpy as np
import bibsisf as bs
from scipy import signal
import matplotlib.pyplot as plt

#################################### INFORMAÇÕES PARA ARQUIVOS    ########################################################################

## IMPORTAÇÃO DE DADOS .CSV

caminho = 'dia4\original\dados_6canais_1500Hz_2025-09-13_16-47-09.csv'
#caminho = 'dados_6canais_1500Hz_2025-08-30_16-01-34.csv' 

dados = np.genfromtxt(caminho, delimiter=';', skip_header=1) # MEU_SINAL.CSV POSSUI 3 VARIAVEIS, tempo, AI0 e AI1

fs = 1500  # Taxa de amostragem (Hz)

# Nome do arquivo que será salvo
nome_arquivo_salvo = "dados_6canais_1500Hz_2025-09-13_16-47-09R.csv"

#### Processo de rotação
rotacao = 1 ### CASO VALOR = 0, NÃO HÁ ROTAÇÃO

rotacao_dinamica_parcial = 0
rotacao_dinamica_total = 1 ## IREMOS SEMPRE CONVERTER O SINAL INTEIRO
verificacao_estatica = 1
verificacao_dinamica = 1
salvar = 1

### seleção de plots
plot_time = 1 # faz plot de todo o sinal amostrado
plot_sinalr = 0 # plota sinal recortado

#### Recorte de tempo para analise estatica e gerar matriz de rotacao
tr_inicio = 0 # para analise estatica
tr_fim = 29 # para analise estatica

#### Recorte de tempo PARA CASO PARCIAL
trd_inicio = 35  # para transformação do sinal dinamico
trd_fim = 60    # para transformação do sinal dinamico




################################################################################################################################################


# Se quiser separar em duas variáveis (tempo e sinal):
X1 = dados[:, 1]
Y1 = dados[:, 2] # 
Z1 = dados[:,3] # 

X2 = dados[:, 4]
Y2 = dados[:, 5] # 
Z2 = dados[:,6] # 


N = len(X1) # tamanho do vetor t

t = np.arange(N) / fs

# Sensibilidades (V/g)
sensibilidade1 = 0.6453  
sensibilidade2 = 0.6512  

# Sensor 1 - remoção do offset (0g)
sinalX1 = X1 - 1.5805  
sinalY1 = Y1 - 1.6937  
sinalZ1 = Z1 - 1.2903  

# Sensor 2 - remoção do offset (0g)
sinalX2 = X2 - 1.6080  
sinalY2 = Y2 - 1.7424  
sinalZ2 = Z2 - 1.3777  

sinalXg1l = sinalX1/sensibilidade1 # conversão de volts para g
sinalYg1l = sinalY1/sensibilidade1 # conversão de volts para g
sinalZg1l = sinalZ1/sensibilidade1 # conversão de volts para g
sinalXg2l = sinalX2/sensibilidade2 # conversão de volts para g
sinalYg2l = sinalY2/sensibilidade2 # conversão de volts para g
sinalZg2l = sinalZ2/sensibilidade2 # conversão de volts para g

if plot_time == 1:

    #bs.plot_sinal_e_espectro(t, X, t, Y,Z); ## Plots
    #bs.plot_sinal_e_espectro(t, sinalX, t, sinalY,sinalZ); ## Plots
    #bs.plot_sinal_e_espectro(t, sinalXg, t, sinalYg,sinalZg); ## Plots

    #bs.plot_xyz_time(t, X, Y, Z, units="g",title="Análise temporal XYZ", show_mean=True)
    bs.plot_xyz_time(t, sinalXg1l, sinalYg1l, sinalZg1l, units="g",title="Análise temporal XYZ1", show_mean=True)
    bs.plot_xyz_time(t, sinalXg2l, sinalYg2l, sinalZg2l, units="g",title="Análise temporal XYZ2", show_mean=True)

################################################################################################################################################################################################################################################################################################

# Análise em frequencia de sinais brutos 1
t_r, sinal_rX1, N_r, window_r = bs.aplicar_janela(sinalXg1l, t, tr_inicio, tr_fim, "retangular")
_, sinal_rY1, _ , _ = bs.aplicar_janela(sinalYg1l, t, tr_inicio, tr_fim, "retangular")
_, sinal_rZ1, _, _ = bs.aplicar_janela(sinalZg1l, t, tr_inicio, tr_fim, "retangular")

# Análise em frequencia de sinais brutos 2
t_r, sinal_rX2, N_r, window_r = bs.aplicar_janela(sinalXg2l, t, tr_inicio, tr_fim, "retangular")
_, sinal_rY2, _ , _ = bs.aplicar_janela(sinalYg2l, t, tr_inicio, tr_fim, "retangular")
_, sinal_rZ2, _, _ = bs.aplicar_janela(sinalZg2l, t, tr_inicio, tr_fim, "retangular")

if plot_sinalr == 1:

    bs.plot_xyz_time(t_r, sinal_rX1, sinal_rY1, sinal_rZ1, units="g",title="Análise temporal XYZ1", show_mean=True)
    bs.plot_xyz_time(t_r, sinal_rX2, sinal_rY2, sinal_rZ2, units="g",title="Análise temporal XYZ2", show_mean=True)

if rotacao ==1: 
    ### Analise temporal 1

    stats_x1 = bs.analise_temporal(sinal_rX1)  # deve retornar (media, rms, max, min, curtose)
    stats_y1 = bs.analise_temporal(sinal_rY1)
    stats_z1 = bs.analise_temporal(sinal_rZ1)

    stats_x2 = bs.analise_temporal(sinal_rX2)  # deve retornar (media, rms, max, min, curtose)
    stats_y2 = bs.analise_temporal(sinal_rY2)
    stats_z2 = bs.analise_temporal(sinal_rZ2)


    # Sensor 1
    media_x1 = stats_x1[0]
    media_y1 = stats_y1[0]
    media_z1 = stats_z1[0]

    # Sensor 2
    media_x2 = stats_x2[0]
    media_y2 = stats_y2[0]
    media_z2 = stats_z2[0]

    # criação da matriz R

    g_local1 = np.array([media_x1, media_y1, media_z1])
    g_local2 = np.array([media_x2, media_y2, media_z2])

    a_local1 = np.column_stack((sinal_rX1, sinal_rY1, sinal_rZ1))
    a_local2 = np.column_stack((sinal_rX2, sinal_rY2, sinal_rZ2))

    # 2. calcular R (uma vez só)
    R1 = bs.calcular_R(g_local1, gravity_target='-Y')
    R2 = bs.calcular_R(g_local2, gravity_target='-Y', eixo_local='z', eixo_global='+X')  # traseira
    #R2 = bs.calcular_R(g_local2, gravity_target='-Y', eixo_local='z', eixo_global='+Z')  # lateralET
    #R2 = bs.calcular_R(g_local2, gravity_target='-Y')  # mancal motor 
    #R2 = bs.calcular_R(g_local2, gravity_target='-Y', eixo_local='x', eixo_global='+Y')  # teto 

    if verificacao_estatica == 1:
        print("\nR1:", R1)
        print("\nR2:", R2)

        a1_global = bs.transformar(a_local1, R1)
        a2_global = bs.transformar(a_local2, R2)

        #bs.plot_xyz_time(t_r, sinal_rX1, sinal_rY1, sinal_rZ1, units="g",title="Análise temporal XYZ1", show_mean=True)
        #bs.plot_xyz_time(t_r, a1_global[:, 0], a1_global[:, 1], a1_global[:, 2], units="g",title="Análise temporal XYZ1", show_mean=True)

        print("\nMédia local:", a_local1.mean(axis=0))
        print("Média local:", a_local2.mean(axis=0))

        print("\nMédia global:", a1_global.mean(axis=0))
        print("Média global:", a2_global.mean(axis=0))

    #bs.plot_xyz_time(t_r, a1_global[:, 0], a1_global[:, 1], a1_global[:, 2], units="g",title="Análise temporal XYZ1", show_mean=True)

    if rotacao_dinamica_parcial == 1 : 

        # Análise em frequencia de sinais brutos 1
        t_r, sinal_rX1n, N_r, window_r = bs.aplicar_janela(sinalXg1l, t, tr_inicio, tr_fim, "retangular")
        _, sinal_rY1n, _ , _ = bs.aplicar_janela(sinalYg1l, t, tr_inicio, tr_fim, "retangular")
        _, sinal_rZ1n, _, _ = bs.aplicar_janela(sinalZg1l, t, tr_inicio, tr_fim, "retangular")

        # Análise em frequencia de sinais brutos 2
        t_r, sinal_rX2n, N_r, window_r = bs.aplicar_janela(sinalXg2l, t, tr_inicio, tr_fim, "retangular")
        _, sinal_rY2n, _ , _ = bs.aplicar_janela(sinalYg2l, t, tr_inicio, tr_fim, "retangular")
        _, sinal_rZ2n, _, _ = bs.aplicar_janela(sinalZg2l, t, tr_inicio, tr_fim, "retangular")

        a1_localn = np.column_stack((sinal_rX1n, sinal_rY1n, sinal_rZ1n))
        a2_localn = np.column_stack((sinal_rX2n, sinal_rY2n, sinal_rZ2n))

        a1_globaln = bs.transformar(a1_localn, R1)
        a2_globaln = bs.transformar(a2_localn, R2)

    if rotacao_dinamica_total == 1 :
        a1_localn = np.column_stack((sinalXg1l, sinalYg1l, sinalZg1l))
        a2_localn = np.column_stack((sinalXg2l, sinalYg2l, sinalZg2l))

        a1_globaln = bs.transformar(a1_localn, R1)
        a2_globaln = bs.transformar(a2_localn, R2)
        
    if verificacao_dinamica == 1:

        print("\n TESTE DINAMICO")

        print("\nRMS local1 (AC):", np.sqrt(np.mean((a1_localn - a1_localn.mean(axis=0))**2, axis=0)))
        print("RMS local2 (AC):", np.sqrt(np.mean((a2_localn - a2_localn.mean(axis=0))**2, axis=0)))

        print("\nRMS global1 (AC):", np.sqrt(np.mean((a1_globaln - a1_globaln.mean(axis=0))**2, axis=0)))
        print("RMS global2 (AC):", np.sqrt(np.mean((a2_globaln - a2_globaln.mean(axis=0))**2, axis=0)))
    
    if salvar == 1:
        dados = np.column_stack([
        t,
        a1_globaln[:, 0], a1_globaln[:, 1], a1_globaln[:, 2],
        a2_globaln[:, 0], a2_globaln[:, 1], a2_globaln[:, 2]
        ])

        # Cabeçalho
        header = "tempo;x1;y1;z1;x2;y2;z2"



        # Salvar CSV com delimitador ";"
        np.savetxt(nome_arquivo_salvo, dados, delimiter=";", header=header, comments="", fmt="%.6f")

        print(f"Arquivo salvo como: {nome_arquivo_salvo}")