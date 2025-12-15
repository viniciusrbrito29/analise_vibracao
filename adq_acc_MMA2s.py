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

# Grupos de visualização
canais_view_1 = ["Dev1/ai6", "Dev1/ai3", "Dev1/ai7"]  # 1ª janela
canais_view_2 = ["Dev1/ai1", "Dev1/ai5", "Dev1/ai2"]  # 2ª janela

# Todos os canais para LOG final
canais_log = canais_view_1 + canais_view_2
nomes_log = ["AI6","AI3","AI7","AI1","AI5","AI2"]

# ====================== SAÍDA ANALÓGICA =========================
ao_task = nidaqmx.Task()
ao_task.ao_channels.add_ao_voltage_chan("Dev1/ao0", min_val=0.0, max_val=5.0)  # pino 14
ao_task.ao_channels.add_ao_voltage_chan("Dev1/ao1", min_val=0.0, max_val=5.0)  # pino 15

ao_writer = AnalogMultiChannelWriter(ao_task.out_stream, auto_start=True)
ao_writer.write_one_sample(np.array([3.3, 0.0]))
print("[✔] Tensão aplicada: AO0=3.3 V e AO1=0.0 V")

# ====================== FUNÇÃO DE VISUALIZAÇÃO ======================
def visualizar_em_tempo_real(canais, titulo):
    print(f"[VISUALIZAÇÃO] Iniciando: {titulo} -> {', '.join(canais)}")

    task_viz = nidaqmx.Task()
    try:
        for canal in canais:
            adc.add_ai(task_viz, canal, modo=TerminalConfiguration.RSE, vmin=0, vmax=3.3)

        task_viz.timing.cfg_samp_clk_timing(
            rate=taxa_amostragem,
            sample_mode=AcquisitionType.CONTINUOUS,
            samps_per_chan=samples_por_canal
        )

        reader_viz = AnalogMultiChannelReader(task_viz.in_stream)
        n_canais = len(canais)
        dados = np.zeros((n_canais, samples_por_canal))

        plt.ion()
        fig, ax = plt.subplots()
        linhas = [ax.plot(dados[i], label=canais[i].split('/')[-1].upper())[0] for i in range(n_canais)]
        ax.legend()
        ax.set_ylim(0, 3.3)
        ax.set_ylabel("Tensão (V)")
        ax.set_xlabel("Amostras")
        ax.grid(True)
        ax.set_title(f"{titulo} — feche a janela para avançar")

        try:
            while plt.fignum_exists(fig.number):
                reader_viz.read_many_sample(data=dados, number_of_samples_per_channel=samples_por_canal)
                for i in range(n_canais):
                    linhas[i].set_ydata(dados[i])
                fig.canvas.draw()
                fig.canvas.flush_events()
        except Exception as e:
            print(f"[ERRO - Visualização] {e}")
        finally:
            plt.close(fig)
    finally:
        task_viz.close()
        print(f"[VISUALIZAÇÃO] Encerrada: {titulo}")

# ===================== ETAPA 1: VISUALIZAÇÃO (AI6, AI3, AI7) ====================
visualizar_em_tempo_real(canais_view_1, "Janela 1 — AI6, AI3, AI7")

# ===================== ETAPA 2: VISUALIZAÇÃO (AI1, AI5, AI2) ====================
visualizar_em_tempo_real(canais_view_2, "Janela 2 — AI1, AI5, AI2")

# ===================== ETAPA 3: AQUISIÇÃO REAL (TODOS OS 6 CANAIS) =====================
print("[AQUISIÇÃO] Iniciando LOG de todos os canais...")
task = nidaqmx.Task()
try:
    for canal in canais_log:
        adc.add_ai(task, canal, modo=TerminalConfiguration.RSE, vmin=0, vmax=3.3)

    task.timing.cfg_samp_clk_timing(
        rate=taxa_amostragem,
        sample_mode=AcquisitionType.CONTINUOUS,
        samps_per_chan=samples_por_canal
    )

    reader = AnalogMultiChannelReader(task.in_stream)
    dados = np.zeros((len(canais_log), samples_por_canal))

    timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    nome_arquivo = f'dados_6canais_{taxa_amostragem}Hz_{timestamp}.csv'

    # CSV inicial com vírgula (mais rápido na escrita); depois reabrimos e salvamos com ';'
    arquivo_dados = open(nome_arquivo, 'w', newline='')
    arquivo_dados.write(','.join(nomes_log) + '\n')

    print("[AQUISIÇÃO] Coletando dados... Pressione Ctrl+C para encerrar.")
    total_linhas = 0

    try:
        while True:
            reader.read_many_sample(data=dados, number_of_samples_per_channel=samples_por_canal)
            # Transpõe para iterar linha a linha (amostras síncronas entre canais)
            for amostra in dados.T:
                arquivo_dados.write(','.join(f'{v:.6f}' for v in amostra) + '\n')
            arquivo_dados.flush()
            total_linhas += dados.shape[1]
    except KeyboardInterrupt:
        print("\n[✔] Aquisição encerrada pelo usuário.")
    finally:
        arquivo_dados.close()
        print(f"[✔] Dados brutos salvos em: {nome_arquivo} ({total_linhas} amostras por canal)")

    # ===================== PÓS-PROCESSAMENTO: adicionar tempo e usar ';' =====================
    try:
        df = pd.read_csv(nome_arquivo, delimiter=',', engine='python')
        if not df.empty:
            # tempo com passo 1/fs
            vetor_tempo = np.arange(len(df)) / taxa_amostragem
            df.insert(0, 'Tempo(s)', vetor_tempo)
            # salva com separador ';' como você vinha usando
            df.to_csv(nome_arquivo, sep=';', decimal='.', index=False, encoding='utf-8')
            print(f"[✔] Arquivo final salvo (com tempo e ';'): {nome_arquivo}")
        else:
            print(f"[⚠] Arquivo gerado está vazio.")
    except Exception as e:
        print(f"[❌] Erro ao adicionar vetor de tempo: {e}")

finally:
    try:
        task.close()
    except:
        pass
    try:
        ao_task.close()
    except:
        pass
