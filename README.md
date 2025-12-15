# analise_vibracao
Scripts em Python para aquisição e processamento de sinais de aceleração aplicados à análise de vibrações. Utiliza NI USB-6009 e acelerômetros triaxiais, com análise no tempo e frequência (FFT, PSD, coerência), desenvolvidos para o TCC em Engenharia de Controle e Automação.
adcbib.py — Biblioteca auxiliar de aquisição (DAQ)

Este arquivo contém funções utilitárias para configuração padronizada dos canais de entrada analógica do NI-DAQmx.

Função principal:

add_ai()

Simplifica a adição de canais analógicos (aiX) à tarefa de aquisição.

Define tipo de terminal, limites de tensão e encapsula a chamada ao DAQmx.

Evita repetição de código nos scripts de aquisição.

👉 Função de apoio, usada pelos scripts de coleta.

adq_acc_MMA1s.py — Aquisição e visualização (1 sensor)

Script responsável pela aquisição de dados de um acelerômetro triaxial.

Funcionalidades principais:

Configuração da taxa de amostragem e tamanho do buffer.

Alimentação do sensor via saídas analógicas (AO).

Visualização em tempo real dos três eixos (X, Y, Z).

Aquisição contínua com salvamento em CSV.

Inserção automática da coluna de tempo após a coleta.

Uso típico:

Ensaios preliminares.

Testes com apenas um ponto de medição.

Validação rápida do funcionamento do sensor.

adq_acc_MMA2s.py — Aquisição e visualização (2 sensores)

Versão estendida do script de aquisição, voltada para dois acelerômetros triaxiais simultâneos (6 canais).

Funcionalidades adicionais:

Visualização independente de cada sensor antes da coleta.

Aquisição sincronizada dos 6 canais.

Salvamento organizado dos dados em CSV.

Criação automática da base temporal.

Uso típico:

Ensaios principais do TCC.

Análise da transmissão de vibração entre dois pontos do sistema.

bibsisf.py — Biblioteca de processamento de sinais

Este arquivo funciona como uma biblioteca central de processamento, reunindo todas as funções reutilizáveis do projeto.

Principais grupos de funcionalidades:

🔹 Pré-processamento

Remoção de componente DC.

Aplicação de janelas temporais.

Recorte de trechos específicos do sinal.

🔹 Estatística no domínio do tempo

Média, RMS, máximo, mínimo.

Curtose.

RMS móvel e derivada móvel.

🔹 Análise espectral

Cálculo de FFT.

Densidade espectral de potência (PSD – método de Welch).

Funções auxiliares para plotagem e organização dos resultados.

🔹 Análise cruzada

Densidade espectral cruzada (CSD).

Coerência entre sinais.

🔹 Análise de transientes

Cálculo automático do tempo de decaimento de vibração.

Avaliação baseada em RMS móvel.

👉 Este arquivo é a base matemática e numérica de todo o processamento do TCC.

apendice_process.py — Script de processamento dos dados

Script responsável por aplicar as rotinas da biblioteca bibsisf.py aos arquivos CSV adquiridos.

Funcionalidades:

Leitura dos dados experimentais.

Conversão de tensão para aceleração (quando necessário).

Seleção de janelas de análise.

Geração de:

Gráficos no tempo.

FFT e PSD.

CSD e coerência.

Estatísticas descritivas.

Avaliação de decaimento vibracional.

Este script permite ligar diretamente os dados brutos aos resultados apresentados no TCC, funcionando como um pipeline de análise.

rot.py — Correção geométrica e rotação de eixos

Script dedicado à correção da orientação dos sensores, etapa fundamental quando o acelerômetro não está perfeitamente alinhado ao referencial global.

Funcionalidades:

Conversão dos sinais para aceleração em g.

Identificação do vetor gravidade a partir de um trecho estático.

Cálculo da matriz de rotação para alinhar o sensor ao referencial global.

Aplicação da rotação aos sinais dinâmicos.

Exportação de um novo CSV com os dados corrigidos.

Uso típico:

Comparação direta entre sensores instalados em orientações diferentes.

Garantia de consistência geométrica na análise vibracional.
