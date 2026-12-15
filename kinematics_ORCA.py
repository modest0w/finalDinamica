# -*- coding: utf-8 -*-
"""ORCA - manipulador RRPR. Cinemática própria e dinâmica inversa aproximada.

Modelo DH com massas, centros de massa e inércias do CAD recebido, adaptados
à geometria RRPR provisória. Não importa URDF nem meshes; não usa Swift.
A Robotics Toolbox é usada somente para construir e visualizar o modelo DH
em configurações individuais. A animação de trajetória é opcional, e usa
as configurações calculadas pela nossa própria cinemática inversa.
"""
import math
from pathlib import Path
from functools import lru_cache
import numpy as np
import sympy as sp

# ==================== CONFIGURAÇÕES ====================
PASTA_SCRIPT = Path(__file__).resolve().parent
SAIDA = PASTA_SCRIPT / "resultados_ORCA"

# Dimensões do MODELO DH, em metros (não são as dimensões finais do CAD).
h_num, L_num, L4_num = 0.20, 0.50, 0.20
Q_MIN = np.array([-np.pi/2, -np.pi/2, 0.0, -np.pi/2])
Q_MAX = np.array([ np.pi/2,  np.pi/2, 0.15, np.pi/2])
QD_MAX = np.array([0.5, 0.5, 0.1, 0.5])
NOMES = ("Junta 1 - Rotacional", "Junta 2 - Rotacional",
         "Junta 3 - Prismática", "Junta 4 - Rotacional")
G = 9.81
P_INICIAL = (0.65, 0.10, 0.45)
P_FINAL = (0.79, 0.10, 0.45)
N_PONTOS = 101
MIN_PONTOS = 5
MAX_PONTOS = 10001
TEMPO_TOTAL = 5.0
PSI = 0.0  # rad
# True: opções 1 e 2 oferecem visualização individual do modelo DH no PyPlot.
OFERECER_VISUALIZACAO = True

# ==================== CINEMÁTICA DIRETA ====================
theta1, theta2, theta4 = sp.symbols("theta1 theta2 theta4", real=True)
d3, L, L4, h = sp.symbols("d3 L L4 h", real=True)


def matriz_DH(theta, d, a, alpha):
    ct, st, ca, sa = sp.cos(theta), sp.sin(theta), sp.cos(alpha), sp.sin(alpha)
    return sp.Matrix([[ct, -st*ca, st*sa, a*ct],
                      [st, ct*ca, -ct*sa, a*st],
                      [0, sa, ca, d], [0, 0, 0, 1]])


@lru_cache(maxsize=1)
def forward_kinematics():
    A_01 = matriz_DH(theta1, h, 0, sp.pi/2)
    A_12 = matriz_DH(theta2 + sp.pi/2, 0, 0, sp.pi/2)
    A_23 = matriz_DH(0, L + d3, 0, -sp.pi/2)
    A_34 = matriz_DH(theta4 - sp.pi/2, 0, L4, 0)
    return sp.trigsimp(A_01*A_12*A_23*A_34)


def forward_numeric(q, altura=h_num, comprimento=L_num, ferramenta=L4_num):
    t1, t2, d, t4 = q
    valores = {theta1: float(t1), theta2: float(t2), d3: float(d),
               theta4: float(t4), h: altura, L: comprimento, L4: ferramenta}
    return np.array(forward_kinematics().subs(valores).evalf(), dtype=float)


# ==================== CINEMÁTICA INVERSA ====================
def normalizar_angulo(a):
    return (a + math.pi) % (2*math.pi) - math.pi


def inverse_kinematics(x, y, z, h, L, L4, psi):
    """Solução analítica, com teste das duas orientações possíveis do plano."""
    if not np.all(np.isfinite([x, y, z, h, L, L4, psi])):
        raise ValueError("Coordenadas e parâmetros devem ser finitos.")
    r = math.hypot(x, y)
    if r < 1e-10:
        raise ValueError("Singularidade: x=y=0; theta1 não é determinado pela posição.")
    psi = normalizar_angulo(psi)
    yaw = math.atan2(y, x)
    # O caso positivo é a solução usada na trajetória. O caso negativo usa
    # a mesma inclinação psi no plano local associado ao novo theta1.
    for sinal in (1, -1):
        t1 = normalizar_angulo(yaw if sinal == 1 else yaw + math.pi)
        rp = sinal*r - L4*math.cos(psi)
        zp = z - h - L4*math.sin(psi)
        D = math.hypot(rp, zp)
        if D < 1e-10:
            continue
        t2 = math.atan2(zp, rp)
        q = np.array([t1, t2, D-L, normalizar_angulo(psi-t2)])
        if dentro_posicao(q):
            return tuple(q)
    raise ValueError("Alvo sem solução dentro dos limites para a inclinação psi informada.")


# ==================== LIMITES ARTICULARES ====================
def dentro_posicao(q):
    q = np.asarray(q, dtype=float)
    return (q.shape == (4,) and np.all(np.isfinite(q))
            and np.all(q >= Q_MIN - 1e-9) and np.all(q <= Q_MAX + 1e-9))


def validate_joints(q, qd=None):
    q = np.atleast_2d(np.asarray(q, dtype=float))
    if q.shape[1] != 4 or not len(q) or not np.all(np.isfinite(q)):
        raise ValueError("\nPosições articulares inválidas.")
    if qd is not None:
        qd = np.atleast_2d(np.asarray(qd, dtype=float))
        if qd.shape != q.shape or not np.all(np.isfinite(qd)):
            raise ValueError("\nVelocidades articulares inválidas.")
    pos_ok = np.all((q >= Q_MIN - 1e-9) & (q <= Q_MAX + 1e-9), axis=0)
    vel_ok = (np.all(np.abs(qd) <= QD_MAX + 1e-9, axis=0)
              if qd is not None else np.ones(4, dtype=bool))
    
    print("\n========== LIMITES ARTICULARES ==========")

    for j in range(4):
        u = "m" if j == 2 else "rad"
        print(f"\nJ{j+1}: Posição [{q[:,j].min():.6f}, {q[:,j].max():.6f}] {u}"
              f" | {'OK' if pos_ok[j] else 'Fora do limite'}")
        if qd is not None:
            print(f"    Velocidade máxima {np.max(np.abs(qd[:,j])):.6f} {u}/s"
                  f" (Limite {QD_MAX[j]:g}) | {'OK' if vel_ok[j] else 'Fora do limite'}")
    valido = bool(np.all(pos_ok & vel_ok))
    print("\nLimites informados: " + ("Respeitados" if valido else "Violados"))
    return valido


# ==================== TRAJETÓRIA CARTESIANA ====================
def cartesian_trajectory(P_inicial, P_final, n, t):
    if not isinstance(n, (int, np.integer)) or not MIN_PONTOS <= n <= MAX_PONTOS or t <= 0 or not np.isfinite(t):
        raise ValueError(f"Use de {MIN_PONTOS} a {MAX_PONTOS} pontos e duração positiva.")
    pi, pf = np.asarray(P_inicial, float), np.asarray(P_final, float)

    if pi.shape != (3,) or pf.shape != (3,) or not np.all(np.isfinite([pi, pf])):
        raise ValueError("Pontos cartesianos inválidos.")
    
    trajectory = []

    for i in range(n):
        s = i/(n-1)
        instante = s*t
        x = pi[0] + s*(pf[0] - pi[0])
        y = pi[1] + s*(pf[1] - pi[1])
        z = pi[2] + s*(pf[2] - pi[2])
        trajectory.append((x, y, z, instante))
    return trajectory


def solicitar_trajetoria():
    """Lê os parâmetros no terminal; Enter mantém os valores de inspeção padrão."""
    print("\n========== DEFINIÇÃO DA TRAJETÓRIA CARTESIANA ==========")
    print("Informe as coordenadas em metros. Enter mantém o valor entre colchetes.")

    def ler_float(rotulo, padrao):
        texto = input(f"{rotulo} [{padrao:g}]: ").strip()
        valor = float(texto.replace(",", ".")) if texto else float(padrao)
        if not math.isfinite(valor):
            raise ValueError(f"{rotulo}: informe um valor finito.")
        return valor

    print("\nPonto inicial do efetuador:")
    pi = tuple(ler_float(f"{eixo} inicial (m)", valor)
               for eixo, valor in zip(("X", "Y", "Z"), P_INICIAL))
    print("\nPonto final do efetuador:")
    pf = tuple(ler_float(f"{eixo} final (m)", valor)
               for eixo, valor in zip(("X", "Y", "Z"), P_FINAL))
    psi = math.radians(ler_float("Inclinação constante da ferramenta (°)",
                                 math.degrees(PSI)))
    duracao = ler_float("Tempo total (s)", TEMPO_TOTAL)
    texto = input(f"Número de pontos [{N_PONTOS}]: ").strip()
    n = int(texto) if texto else N_PONTOS
    if not MIN_PONTOS <= n <= MAX_PONTOS or duracao <= 0:
        raise ValueError(f"Use de {MIN_PONTOS} a {MAX_PONTOS} pontos e duração positiva.")
    return dict(P_inicial=pi, P_final=pf, n=n, t=duracao, psi=psi)


def resumo_trajetoria(parametros):
    print(f"\nPonto inicial (m): {parametros['P_inicial']}")
    print(f"Ponto final (m):   {parametros['P_final']}")
    print(f"Inclinação da ferramenta: {math.degrees(parametros['psi']):g}°")
    print(f"Duração: {parametros['t']:g} s; "
          f"{parametros['n']} pontos.")


def gerar_juntas(P_inicial=P_INICIAL, P_final=P_FINAL, n=N_PONTOS,
                 t=TEMPO_TOTAL, psi=PSI):
    trajectory = cartesian_trajectory(P_inicial, P_final, n, t)
    # Verifica também se a reta cruza o eixo z entre dois pontos amostrados.
    # Nesse caso a orientação da base não é determinada por x,y.
    xy0 = np.asarray(P_inicial, dtype=float)[:2]
    delta = np.asarray(P_final, dtype=float)[:2] - xy0
    norma2 = delta @ delta
    s_min = float(np.clip(-(xy0 @ delta)/norma2, 0., 1.)) if norma2 else 0.
    if np.linalg.norm(xy0 + s_min*delta) < 1e-10:
        raise ValueError("A reta passa pelo eixo z (x=y=0): singularidade da solução adotada.")
    joints = []
    for i, (x, y, z, instante) in enumerate(trajectory):
        try:
            q = inverse_kinematics(x, y, z, h_num, L_num, L4_num, psi)
        except ValueError as exc:
            raise ValueError(f"Ponto {i}, t={instante:.3f} s: {exc}") from exc
        if joints and abs(q[0] - joints[-1][0]) > np.pi/2:
            raise ValueError(f"Ponto {i}: mudança descontínua de ramo da cinemática inversa.")
        joints.append((*q, instante))
    return np.asarray(joints, dtype=float)


def imprimir_trajetoria(joints):
    print("\nPonto | Tempo (s) | Theta1 (°) | Theta2 (°) |    d3 (m) | Theta4 (°)")
    for i, (t1, t2, d, t4, instante) in enumerate(joints):
        print(f"{i:5d} | {instante:9.3f} | {math.degrees(t1):10.3f} | "
              f"{math.degrees(t2):10.3f} | {d:9.6f} | {math.degrees(t4):10.3f}")


# ==================== MODELO DINÂMICO APROXIMADO ====================
# Massas, COM e tensores no referencial de cada mesh do URDF Mont1.SLDASM.
# Os COM transversais ~1e-15 m foram arredondados para zero. O corpo base_link
# é assumido móvel na junta virtual de yaw. As orientações dos corpos são
# adaptadas ao RRPR: Link2 +x, Link3 +z, Link4 -x ao longo dos respectivos elos.
# Não há atrito, carga externa, motores, contato nem inércia da plataforma.
MASSAS = (1.5671, 0.69488, 2.7303, 2.2339)
COM = (np.array([0., 0., .041007]), np.array([.067917, 0., 0.]),
       np.array([0., 0., .25803]), np.array([-.13534, 0., 0.]))


def tensor(ixx, iyy, izz, ixy, ixz, iyz):
    return np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])


INERCIAS = (
    tensor(.003343, .0038498, .0031475, 1.7867e-20, -7.0119e-20, -1.5803e-20),
    tensor(.00048078, .0035895, .0034908, 1.883e-19, 2.5919e-19, 1.002e-20),
    tensor(.044212, .044705, .0022373, 2.6772e-10, 5.8905e-16, -3.965e-18),
    tensor(.00099243, .0204, .020301, 7.1468e-20, -8.4186e-19, 1.007e-20),
)
# Rotação do referencial original de cada mesh para o referencial adaptado.
B3 = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])  # Ry(pi/2)
B4 = np.diag([-1., -1., 1.])  # Rz(pi)


def dynamic_model(q, L_num, altura=h_num):
    """Retorna M(q), G(q) via Jacobianos dos centros de massa."""
    t1, t2, d, t4 = np.asarray(q, dtype=float)
    psi = t2+t4
    ez = np.array([0., 0., 1.])
    er = np.array([np.cos(t1), np.sin(t1), 0.])
    et = np.array([-np.sin(t1), np.cos(t1), 0.])
    u = np.cos(t2)*er + np.sin(t2)*ez
    v = -np.sin(t2)*er + np.cos(t2)*ez
    w = np.cos(psi)*er + np.sin(psi)*ez
    vw = -np.sin(psi)*er + np.cos(psi)*ez

    R1 = np.column_stack((er, et, ez))
    Ra = np.column_stack((u, et, v))
    Rw = np.column_stack((w, et, vw))
    rotacoes = (R1, Ra, Ra@B3, Rw@B4)
    p1 = np.zeros(3)
    p2 = altura*ez
    p3 = p2 + d*u
    p4 = p2 + (L_num+d)*u
    origens = (p1, p2, p3, p4)
    eixos = (ez, -et, u, -et)

    M = np.zeros((4,4))
    grav = np.zeros(4)
    for i, (massa, c, I, R, origem) in enumerate(zip(MASSAS, COM, INERCIAS, rotacoes, origens)):
        pc = origem + R@c
        Jv = np.zeros((3,4))
        Jw = np.zeros((3,4))
        for j in range(i+1):
            if j == 2:  # prismática
                Jv[:,j] = eixos[j]
            else:       # rotacional
                Jv[:,j] = np.cross(eixos[j], pc-origens[j])
                Jw[:,j] = eixos[j]
        I_global = R@I@R.T
        M += massa*(Jv.T@Jv) + Jw.T@I_global@Jw
        grav += massa*G*Jv[2,:]
    return M, grav


def inverse_dynamics(q, qd, qdd, L_num):
    """Euler-Lagrange: tau = M qdd + C(q,qd) qd + G."""
    q, qd, qdd = map(lambda a: np.asarray(a, dtype=float), (q, qd, qdd))
    M, grav = dynamic_model(q, L_num)
    eps = 1e-6
    dM = np.zeros((4,4,4))
    for k in range(4):
        delta = np.zeros(4)
        delta[k] = eps
        Mp, _ = dynamic_model(q+delta, L_num)
        Mm, _ = dynamic_model(q-delta, L_num)
        dM[k] = (Mp-Mm)/(2*eps)
    M_dot = np.einsum("k,kij->ij", qd, dM)
    Cqd = M_dot@qd - 0.5*np.array([qd@dM[k]@qd for k in range(4)])
    return M@qdd + Cqd + grav


# ==================== ANÁLISE DINÂMICA E GRÁFICOS ====================
def derivadas_articulares(joints):
    """Posições, velocidades e acelerações em SI por diferenças finitas."""
    joints = np.asarray(joints, dtype=float)
    if joints.ndim != 2 or joints.shape[1] != 5 or len(joints) < MIN_PONTOS:
        raise ValueError(f"joints deve ser uma matriz N x 5, N >= {MIN_PONTOS}.")
    if not np.all(np.isfinite(joints)) or np.any(np.diff(joints[:, 4]) <= 0):
        raise ValueError("Dados não finitos ou vetor de tempo não crescente.")
    q, tempo = joints[:, :4].copy(), joints[:, 4]
    # Os ângulos são limitados a [-pi/2, pi/2]. Não desenrolar além dos limites.
    qd = np.gradient(q, tempo, axis=0, edge_order=2)
    qdd = np.gradient(qd, tempo, axis=0, edge_order=2)
    if not np.all(np.isfinite(qd)) or not np.all(np.isfinite(qdd)):
        raise ValueError("Derivadas não finitas; verifique a duração e a amostragem.")
    return q, qd, qdd, tempo


def dynamic_analysis(joints, L_num, exibir=True, pasta_saida=SAIDA):
    import matplotlib.pyplot as plt
    q, qd, qdd, tempo = derivadas_articulares(joints)
    valido = validate_joints(q, qd)
    if not valido:
        print("ATENÇÃO: os gráficos serão apenas diagnósticos de uma trajetória inválida.")
    tau = np.array([inverse_dynamics(qi, vi, ai, L_num)
                    for qi, vi, ai in zip(q, qd, qdd)])
    print("\n========== ESFORÇOS ARTICULARES ESTIMADOS ==========")
    for j in range(4):
        unidade = "N" if j == 2 else "N.m"
        print(f"J{j+1}: máximo absoluto = {np.max(np.abs(tau[:,j])):.6f} {unidade}")
        un_acel = "m/s²" if j == 2 else "rad/s²"
        print(f"    Aceleração máxima absoluta = {np.max(np.abs(qdd[:, j])):.6f} {un_acel}")
    print("Modelo RRPR aproximado: sem atrito, cargas externas ou motores.")
    print("Limites de aceleração e esforço dos atuadores não informados.")

    pasta_saida = Path(pasta_saida)
    pasta_saida.mkdir(parents=True, exist_ok=True)
    dados = np.column_stack((tempo, q, qd, qdd, tau))
    cabecalho = ("tempo_s,theta1_rad,theta2_rad,d3_m,theta4_rad,"
                 "w1_rad_s,w2_rad_s,v3_m_s,w4_rad_s,"
                 "a1_rad_s2,a2_rad_s2,a3_m_s2,a4_rad_s2,"
                 "tau1_Nm,tau2_Nm,F3_N,tau4_Nm")
    np.savetxt(pasta_saida/"analise_dinamica.csv", dados, delimiter=",",
               header=cabecalho, comments="", fmt="%.10g")

    figuras = []
    for j in range(4):
        unidade = "m" if j == 2 else "rad"
        esforco = "Força" if j == 2 else "Torque"
        unidades = (unidade, unidade+"/s", unidade+"/s²", "N" if j == 2 else "N·m")
        titulos = ("Posição", "Velocidade", "Aceleração", esforco)
        fig, axs = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
        fig.suptitle(NOMES[j] + " | Modelo RRPR aproximado", fontsize=14)
        for k, (ax, valores, titulo, un) in enumerate(zip(axs.flat, (q,qd,qdd,tau), titulos, unidades)):
            ax.plot(tempo, valores[:,j], linewidth=1.8)
            ax.set(title=titulo, xlabel="Tempo (s)", ylabel=un, xlim=(tempo[0],tempo[-1]))
            ax.grid(True, alpha=.3)
            if k == 0:
                # Limites informados no texto, sem achatar as curvas com linhas distantes.
                ax.text(.02,.97, f"Lim.: {Q_MIN[j]:.3g} a {Q_MAX[j]:.3g}",
                        transform=ax.transAxes, va="top", fontsize=8)
        fig.savefig(pasta_saida/f"junta_{j+1}.png", dpi=180)
        figuras.append(fig)
    print(f"\nGráficos e CSV salvos em: {pasta_saida.resolve()} (sobrescreve a análise anterior).")
    if exibir:
        plt.show()
    for fig in figuras:
        plt.close(fig)
    return q, qd, qdd, tau


# ==================== MODELO DH NA ROBOTICS TOOLBOX ====================
def propriedades_DH():
    """Converte COM e inércias do CAD adaptado aos referenciais DH clássicos.

    R transforma um vetor do referencial inercial original para o DH do elo.
    r é relativo à origem DH do elo, não à origem da sua junta.
    I continua referida ao centro de massa (sem translação de eixo).
    Essas transformações reproduzem as hipóteses de dynamic_model().
    """
    rotacoes = (
        np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]]),
        np.array([[0., 0., 1.], [0., -1., 0.], [1., 0., 0.]]),
        np.array([[-1., 0., 0.], [0., 0., -1.], [0., -1., 0.]]),
        np.array([[-1., 0., 0.], [0., 0., 1.], [0., 1., 0.]])
    )
    deslocamentos = (
        np.array([0., -h_num, 0.]),
        np.zeros(3),
        np.array([0., L_num, 0.]),
        np.array([-L4_num, 0., 0.])
    )
    return tuple((m, R @ c + p, R @ I @ R.T)
                 for m, c, I, R, p in zip(MASSAS, COM, INERCIAS,
                                          rotacoes, deslocamentos))


def load_robot():
    """Cria o RRPR diretamente da tabela DH, sem nenhum arquivo externo."""
    import roboticstoolbox as rtb

    propriedades = propriedades_DH()

    def parametros(i):
        m, r, I = propriedades[i]
        return dict(m=m, r=r, I=I, qlim=[Q_MIN[i], Q_MAX[i]],
                    Jm=0., B=0., Tc=[0., 0.], G=1.)

    elos = [
        rtb.RevoluteDH(d=h_num, a=0., alpha=np.pi/2, **parametros(0)),
        rtb.RevoluteDH(d=0., a=0., alpha=np.pi/2,
                       offset=np.pi/2, **parametros(1)),
        rtb.PrismaticDH(theta=0., a=0., alpha=-np.pi/2,
                        offset=L_num, **parametros(2)),
        rtb.RevoluteDH(d=0., a=L4_num, alpha=0.,
                       offset=-np.pi/2, **parametros(3)),
    ]
    robot = rtb.DHRobot(elos, name="ORCA RRPR - modelo DH")
    robot.gravity = np.array([0., 0., -G])
    return robot


def move_robot(q, robot=None):
    """Exibe apenas uma configuração calculada por nossa cinemática."""
    q = np.asarray(q, dtype=float)
    if not dentro_posicao(q):
        raise ValueError("Configuração fora dos limites articulares.")
    if robot is None:
        robot = load_robot()
    robot.q = q.copy()
    print("Feche a janela gráfica para voltar ao menu.")
    robot.plot(q, backend="pyplot", block=True, limits=[-1., 1., -1., 1., -0.8, 1.2])


def visualizar_se_solicitado(q):
    if OFERECER_VISUALIZACAO and input("Visualizar configuração no modelo DH? [S/n]: ").strip().lower() in ("", "s", "sim"):
        try:
            move_robot(q)
        except Exception as exc:
            print(f"Falha na visualização: {type(exc).__name__}: {exc}")
            print("Os resultados da cinemática continuam disponíveis.")


def simulate_trajectory(joints):
    """Animação opcional; usa exclusivamente q gerado pela nossa cinemática."""
    q, qd, _, tempo = derivadas_articulares(joints)
    if not validate_joints(q, qd):
        raise ValueError("Animação cancelada: trajetória fora dos limites informados.")
    robot = load_robot()
    print("Exibição cinemática, não simulação física de atuadores. Feche a janela para voltar.")
    robot.plot(q, backend="pyplot", block=True, dt=float(tempo[1]-tempo[0]),
               limits=[-1., 1., -1., 1., -0.8, 1.2])


def ler_numero(rotulo):
    valor = float(input(rotulo).strip().replace(",", "."))
    if not math.isfinite(valor):
        raise ValueError("Informe um valor numérico finito.")
    return valor


# ==================== PROGRAMA PRINCIPAL ====================
def main():
    # Guarda a última trajetória calculada com sucesso nesta execução do programa.
    joints_trajetoria = None
    parametros_trajetoria = None
    while True:
        print("\n========== MANIPULADOR ROBÓTICO (RRPR) - ORCA ==========\n")
        print("1 - Cinemática direta")
        print("2 - Cinemática inversa")
        print("3 - Execução de trajetória cartesiana")
        print("4 - Modelo DH: Massas, inércias e visualização")
        print("5 - Análise dinâmica da trajetória (Gráficos)")
        print("0 - Sair\n")

        opcao = input("Escolha uma opção: ").strip()

        if opcao == "0":
            print("\nPrograma encerrado.")
            return
        try:
            if opcao == "1":
                q = np.array([math.radians(ler_numero("Theta1 (°): ")),
                              math.radians(ler_numero("Theta2 (°): ")),
                              ler_numero("d3 (m): "),
                              math.radians(ler_numero("Theta4 (°): "))])
                if not validate_joints(q):
                    raise ValueError("\nConfiguração fora dos limites.")
                A = forward_numeric(q)
                print("\nMatriz A_04:")
                print(np.array2string(A, precision=6, suppress_small=True))
                x, y, z = A[:3,3]
                print(f"X = {x:.6f} m | Y = {y:.6f} m | Z = {z:.6f} m")
                print(f"Psi = {math.degrees(q[1]+q[3]):.3f}°")
                visualizar_se_solicitado(q)

            elif opcao == "2":
                x, y, z = (ler_numero(f"{a} (m): ") for a in ("X", "Y", "Z"))
                psi = math.radians(ler_numero("Psi (°): "))
                q = np.array(inverse_kinematics(x,y,z,h_num,L_num,L4_num,psi))
                print(f"Theta1 = {math.degrees(q[0]):.6f}°")
                print(f"Theta2 = {math.degrees(q[1]):.6f}°")
                print(f"d3 = {q[2]:.6f} m")
                print(f"Theta4 = {math.degrees(q[3]):.6f}°")
                validate_joints(q)
                visualizar_se_solicitado(q)

            elif opcao == "3":
                # Invalida a trajetória anterior para não analisar dados antigos
                # se uma nova tentativa de definição falhar.
                joints_trajetoria = None
                parametros_trajetoria = None
                parametros = solicitar_trajetoria()
                joints = gerar_juntas(**parametros)
                imprimir_trajetoria(joints)
                resumo_trajetoria(parametros)
                q, qd, _, _ = derivadas_articulares(joints)
                valido = validate_joints(q, qd)
                joints_trajetoria = joints
                parametros_trajetoria = parametros
                if not valido:
                    print("\nTrajetória fora dos limites.")

                print("\nTrajetória armazenada. Opção 5 para visualizar os gráficos.")

            elif opcao == "4":
                print("\n========== MODELO DH COM PROPRIEDADES FÍSICAS ==========")
                print("Material informado: alumínio 6061. Geometria RRPR provisória.")
                print(f"Massa total dos corpos: {sum(MASSAS):.5f} kg")
                for j, (m, r, I) in enumerate(propriedades_DH()):
                    print(f"\nJunta {j+1} | massa: {m:.5f} kg")
                    print("Centro de massa no referencial DH (m):", r)
                    print("Tensor de inércia no referencial DH (kg.m²):")
                    print(I)
                robot = load_robot()
                print("\nModelo DH na Robotics Toolbox:")
                print(robot)
                print("Graus de liberdade:", robot.n)
                print("Limites de posição:\n", robot.qlim)
                if input("Visualizar na configuração zero? [S/n]: ").strip().lower() in ("", "s", "sim"):
                    move_robot(np.zeros(4), robot)

            elif opcao == "5":
                if joints_trajetoria is None:
                    print("\nNenhuma trajetória definida. Informe os parâmetros para a análise.")
                    parametros = solicitar_trajetoria()
                    joints = gerar_juntas(**parametros)
                    joints_trajetoria = joints
                    parametros_trajetoria = parametros
                else:
                    print("\nAnalisando a última trajetória definida nesta execução do programa.")
                resumo_trajetoria(parametros_trajetoria)
                dynamic_analysis(joints_trajetoria, L_num)

        except (ValueError, OSError, ImportError) as exc:
            print(f"Erro: {exc}")
        except Exception as exc:
            print(f"Erro ({type(exc).__name__}): {exc}")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nPrograma encerrado.")
