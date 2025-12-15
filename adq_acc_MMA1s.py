import nidaqmx
from nidaqmx.constants import TerminalConfiguration, AcquisitionType
from nidaqmx.stream_readers import AnalogMultiChannelReader
from nidaqmx.stream_writers import AnalogMultiChannelWriter
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime
import adcbib as adc

# ====================== PARÂMETROS GERAIS ======================
taxa_amostragem = 1500  # Hz
samples_por_canal = 100
canais = ["Dev1/ai6", "Dev1/ai3", "Dev1/ai7"]  # AI0, AI4, AI1

# ====================== SAÍDA ANALÓGICA =========================
ao_task = nidaqmx.Task()
ao_task.ao_channels.add_ao_voltage_chan("Dev1/ao0", min_val=0.0, max_val=5.0)  # pino 14
ao_task.ao_channels.add_ao_voltage_chan("Dev1/ao1", min_val=0.0, max_val=5.0)  # pino 15

ao_writer = AnalogMultiChannelWriter(ao_task.out_stream, auto_start=True)
ao_writer.write_one_sample(np.array([3.3, 3.3]))

print("[✔] Tensão de 3.3 V aplicada em AO0 e 0V em AO1.")

# ===================== ETAPA 1: VISUALIZAÇÃO ====================
print("[ETAPA 1] Iniciando visualização em tempo real...")

task_viz = nidaqmx.Task()
for canal in canais:
    adc.add_ai(task_viz, canal, modo=TerminalConfiguration.RSE, vmin=0, vmax=3.3)

task_viz.timing.cfg_samp_clk_timing(
    rate=taxa_amostragem,
    sample_mode=AcquisitionType.CONTINUOUS,
    samps_per_chan=samples_por_canal
)

reader_viz = AnalogMultiChannelReader(task_viz.in_stream)
dados = np.zeros((3, samples_por_canal))

plt.ion()
fig, ax = plt.subplots()
linhas = (
    ax.plot(dados[0], label='AI0')[0],
    ax.plot(dados[1], label='AI4')[0],
    ax.plot(dados[2], label='AI1')[0]
)
ax.legend()
ax.set_ylim(0, 3.3)
ax.set_ylabel("Tensão (V)")
ax.set_xlabel("Amostras")
plt.grid(True)
plt.title("Visualização em tempo real — feche a janela para iniciar gravação")

try:
    while plt.fignum_exists(fig.number):
        reader_viz.read_many_sample(data=dados, number_of_samples_per_channel=samples_por_canal)
        for i in range(3):
            linhas[i].set_ydata(dados[i])
        fig.canvas.draw()
        fig.canvas.flush_events()
except Exception as e:
    print(f"[ERRO - Visualização] {e}")
finally:
    task_viz.close()
    plt.close(fig)

# ===================== ETAPA 2: AQUISIÇÃO REAL =====================
print("[ETAPA 2] Iniciando aquisição real de dados...")

task = nidaqmx.Task()
for canal in canais:
    adc.add_ai(task, canal, modo=TerminalConfiguration.RSE, vmin=0, vmax=3.3)

task.timing.cfg_samp_clk_timing(
    rate=taxa_amostragem,
    sample_mode=AcquisitionType.CONTINUOUS,
    samps_per_chan=samples_por_canal
)

reader = AnalogMultiChannelReader(task.in_stream)
dados = np.zeros((3, samples_por_canal))

timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
nome_arquivo = f'dados_{taxa_amostragem}Hz_{timestamp}.csv'

arquivo_dados = open(nome_arquivo, 'w', newline='')
arquivo_dados.write('AI0,AI4,AI1\n')

print("[AQUISIÇÃO] Coletando dados... Pressione Ctrl+C para encerrar.")

try:
    while True:
        reader.read_many_sample(data=dados, number_of_samples_per_channel=samples_por_canal)
        for ai0, ai4, ai1 in zip(dados[0], dados[1], dados[2]):
            arquivo_dados.write(f'{ai0:.6f},{ai4:.6f},{ai1:.6f}\n')
        arquivo_dados.flush()
except KeyboardInterrupt:
    print("\n[✔] Aquisição encerrada pelo usuário.")
finally:
    arquivo_dados.close()
    task.close()
    ao_task.close()
    print(f"[✔] Dados brutos salvos em: {nome_arquivo}")

# Pós-processamento: adicionar vetor de tempo
try:
    df = pd.read_csv(nome_arquivo, delimiter=',', engine='python')
    if not df.empty:
        vetor_tempo = [i / taxa_amostragem for i in range(len(df))]
        df.insert(0, 'Tempo(s)', vetor_tempo)
        df.to_csv(nome_arquivo, sep=';', decimal='.', index=False, encoding='utf-8')
        print(f"[✔] Arquivo final salvo com tempo: {nome_arquivo}")
    else:
        print(f"[⚠] Arquivo gerado está vazio.")
except Exception as e:
    print(f"[❌] Erro ao adicionar vetor de tempo: {e}")
