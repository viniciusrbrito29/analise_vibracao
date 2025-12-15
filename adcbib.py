from nidaqmx.constants import TerminalConfiguration

def add_ai(task, canal, modo=TerminalConfiguration.RSE, vmin=-10.0, vmax=10.0):
    """
    Adiciona um canal de entrada analógica à tarefa especificada.

    Parâmetros:
    - task: objeto nidaqmx.Task já criado
    - canal: string do canal (ex: "Dev1/ai0")
    - modo: configuração de terminal (RSE, DIFF, etc.)
    - vmin: tensão mínima esperada
    - vmax: tensão máxima esperada
    """
    task.ai_channels.add_ai_voltage_chan(
        canal,
        terminal_config=modo,
        min_val=vmin,
        max_val=vmax
    )
