import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy.integrate import odeint
import os


#  FUNÇÃO DA EDO E RESOLUÇÃO (Matemática)

def modelo(y, t, c):
    x, v = y
    m = 1.0
    k = 40.0
    F_externa = 40.0  # Força constante do dedo no gatilho
    
    dxdt = v
    dvdt = (F_externa - c * v - k * x) / m
    return [dxdt, dvdt]

# Condições Iniciais e Tempo da EDO
y0 = [0.0, 0.0]
t = np.linspace(0, 3, 300)

# Resolvendo o modelo matemático superamortecido (Recoil: c = 13.0)
amortecimento = 13.0 
solucao_edo = odeint(modelo, y0, t, args=(amortecimento,))
posicoes_edo = solucao_edo[:, 0]


# PROCESSAMENTO DOS DADOS REAIS (Tracker)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tem_dados_reais = False
y_real_interp = np.zeros_like(t)  # Fallback seguro

# Suporta execução tanto na raiz do projeto quanto dentro de src/
candidatos_csv = [
    os.path.join(BASE_DIR, 'data', 'dados_jogo.csv'),
    os.path.join(BASE_DIR, 'data', 'dados_jogo.csv.txt'),
    'dados_jogo.csv',
    os.path.join('data', 'dados_jogo.csv'),
]
caminho_csv = next((p for p in candidatos_csv if os.path.exists(p)), candidatos_csv[0])

try:
    if os.path.exists(caminho_csv):
        # Lê os dados do arquivo CSV
        dados_reais = pd.read_csv(caminho_csv, sep=';', decimal=',')
        
        # Ajusta o tempo para começar do zero
        t_real = dados_reais['t'].values
        t_real = t_real - t_real[0] 
        
        # Pega os valores de Y, zera a origem e normaliza (escala de 0 a 1)
        y_real = dados_reais['y'].values
        y_real_zerado = y_real - y_real[0]
        y_real_norm = y_real_zerado / np.max(np.abs(y_real_zerado))
        
        # Filtro de Média Móvel (Tendência com janela de 8 frames)
        y_tendencia = pd.Series(y_real_norm).rolling(window=8, min_periods=1).mean().values
        
        # Sincroniza os dados reais com o tempo da simulação (Interpolação)
        y_real_interp = np.interp(t, t_real, y_tendencia)
        tem_dados_reais = True
        print(" Dados do Tracker carregados e sincronizados com sucesso!")
    else:
        print(" Aviso: 'dados_jogo.csv' não encontrado. Os gráficos reais não serão gerados.")
except Exception as e:
    print(f" Erro ao processar '{caminho_csv}': {e}")



# 2. GERAR A TABELA E EXPORTAR PARA CSV

df_completo = pd.DataFrame({
    'Tempo (s)': t,
    'Cenario (x)': posicoes_edo
})
if tem_dados_reais:
    df_completo['Jogo Real (x)'] = y_real_interp

caminho_saida_csv = os.path.join(BASE_DIR, 'tabela_completa_relatorio.csv')
df_completo.to_csv(caminho_saida_csv, index=False)
print(f" Arquivo '{caminho_saida_csv}' salvo com sucesso!")



# 3. GRÁFICO ESTÁTICO 1: MODELO TEÓRICO

plt.style.use('seaborn-v0_8-whitegrid')
fig1, ax1 = plt.subplots(figsize=(10, 6), dpi=120)

cor_recoil = '#457B9D'
cor_alvo = '#1D3557'

ax1.plot(t, posicoes_edo, label='Modelo Matemático (c=13)', color=cor_recoil, linewidth=2.5, alpha=0.9)
ax1.axhline(y=1.0, color=cor_alvo, linestyle='--', linewidth=2, label='Alvo de Estabilização (x=1)', alpha=0.7)

ax1.set_title('Dinâmica de Deslocamento de Câmera (Teoria)', fontsize=16, fontweight='bold', pad=15)
ax1.set_xlabel('Tempo (s)', fontsize=12, fontweight='bold')
ax1.set_ylabel('Posição da Mira (x)', fontsize=12, fontweight='bold')
ax1.set_xlim(0, 3)
ax1.set_ylim(-0.2, 1.3)
ax1.legend(loc='lower right', frameon=True, shadow=True)
fig1.tight_layout()
caminho_graf1 = os.path.join(BASE_DIR, 'grafico_1_modelos.png')
fig1.savefig(caminho_graf1, dpi=300, bbox_inches='tight')
plt.close(fig1)
print(f"✅ Imagem '{caminho_graf1}' salva para o relatório!")



# 4. GRÁFICO ESTÁTICO 2: REAL vs MODELO

if tem_dados_reais:
    fig2, ax2 = plt.subplots(figsize=(10, 6), dpi=120)
    ax2.scatter(t_real, y_real_norm, color='#E63946', alpha=0.3, s=20, label='Tracker Bruto (Ruído RNG)')
    ax2.plot(t, y_real_interp, color='#F4A261', linewidth=2.5, linestyle='-.', label='Jogo Real (Tendência)')
    ax2.plot(t, posicoes_edo, color='#1D3557', linewidth=3.5, label='Modelo EDO (c=13)')
    ax2.axhline(y=1.0, color='#888888', linestyle='--', linewidth=1.5)
    
    ax2.set_title('Comparação: Dados Reais (Tracker) vs Modelo Matemático', fontsize=16, fontweight='bold', pad=15)
    ax2.set_xlabel('Tempo (s)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Recuo Vertical (x)', fontsize=12, fontweight='bold')
    ax2.set_xlim(0, 3)
    ax2.set_ylim(-0.2, 1.3)
    ax2.legend(loc='lower right', frameon=True, shadow=True)
    fig2.tight_layout()
    caminho_graf2 = os.path.join(BASE_DIR, 'grafico_2_comparacao.png')
    fig2.savefig(caminho_graf2, dpi=300, bbox_inches='tight')
    plt.close(fig2)
    print(f" Imagem '{caminho_graf2}' salva para o relatório!")



# 5. ANIMAÇÃO FINAL (Para a Apresentação)

plt.style.use('dark_background')

fig_anim, (ax_grafico, ax_mira) = plt.subplots(2, 1, figsize=(11, 7), gridspec_kw={'height_ratios': [3, 1]})
fig_anim.suptitle('Simulação Física: Equação Diferencial vs Motor de Jogo', fontsize=15, fontweight='bold', color='white')
fig_anim.canvas.manager.set_window_title('Simulador de Recuo de Mira')

# Eixo do Gráfico
ax_grafico.set_xlim(0, 3)
ax_grafico.set_ylim(-0.2, 1.3)
ax_grafico.set_ylabel('Deslocamento (x)', fontsize=11)
ax_grafico.axhline(y=1.0, color='#888888', linestyle='--', alpha=0.7, label='Alvo (x=1)')
ax_grafico.grid(True, linestyle=':', alpha=0.3)

cor_EDO = '#00E5FF'   # Ciano
cor_Real = '#F4A261'  # Laranja

linha_edo, = ax_grafico.plot([], [], color=cor_EDO, lw=3, label='Modelo EDO (c=13)')
if tem_dados_reais:
    linha_real, = ax_grafico.plot([], [], color=cor_Real, lw=2, linestyle='-.', label='Jogo Real (Tracker)')

ax_grafico.legend(loc='lower right', facecolor='black', edgecolor='white')
texto_tempo = ax_grafico.text(0.02, 0.90, '', transform=ax_grafico.transAxes, color='white', fontsize=12, fontweight='bold')

# Eixo da Mira (Embaixo)
ax_mira.set_xlim(-0.2, 1.8)
ax_mira.set_ylim(-1.5, 1.5)
ax_mira.get_yaxis().set_visible(False) 
ax_mira.set_xlabel('Deslocamento Físico da Tela', fontsize=11)
ax_mira.axvline(x=1.0, color='#888888', linestyle='--', lw=2, alpha=0.7) 

ax_mira.plot(1.0, 0.3, marker='|', color='white', markersize=20, alpha=0.5) 
if tem_dados_reais:
    ax_mira.plot(1.0, -0.3, marker='|', color='white', markersize=20, alpha=0.5) 

ponto_edo, = ax_mira.plot([], [], marker='o', color=cor_EDO, markersize=12)
if tem_dados_reais:
    ponto_Real, = ax_mira.plot([], [], marker='o', color=cor_Real, markersize=10, alpha=0.8)

# Funções de Atualização
def iniciar():
    linha_edo.set_data([], [])
    ponto_edo.set_data([], [])
    texto_tempo.set_text('')
    if tem_dados_reais:
        linha_real.set_data([], [])
        ponto_Real.set_data([], [])
        return linha_edo, linha_real, ponto_edo, ponto_Real, texto_tempo
    return linha_edo, ponto_edo, texto_tempo

def atualizar(frame):
    linha_edo.set_data(t[:frame], posicoes_edo[:frame])
    ponto_edo.set_data([posicoes_edo[frame]], [0.3])
    texto_tempo.set_text(f'Tempo: {t[frame]:.2f} s')
    
    if tem_dados_reais:
        linha_real.set_data(t[:frame], y_real_interp[:frame])
        ponto_Real.set_data([y_real_interp[frame]], [-0.3])
        return linha_edo, linha_real, ponto_edo, ponto_Real, texto_tempo
        
    return linha_edo, ponto_edo, texto_tempo

print(" A iniciar a simulação visual... (Clique na janela para pausar)")
anim = animation.FuncAnimation(fig_anim, atualizar, frames=len(t), init_func=iniciar, 
                               interval=10, blit=True, repeat=True)

# Controle de Pausa com o Mouse
pausado = False
def interagir(event):
    global pausado
    if pausado:
        anim.resume()
    else:
        anim.pause()
    pausado = not pausado

fig_anim.canvas.mpl_connect('button_press_event', interagir)
ax_mira.text(0.5, -1.8, 'Clique na janela para Pausar/Despausar', 
             ha='center', va='center', color='#AAAAAA', fontsize=9, transform=ax_mira.transData)

fig_anim.tight_layout()
plt.show()