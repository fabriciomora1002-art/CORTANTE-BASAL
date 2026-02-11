import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eig

# Configuración de la página
st.set_page_config(page_title="Analizador Sismico Completo", layout="wide")

# --- FUNCIONES DE APOYO ---

def obtenerFaFv_ASCE(Ss, S1, Sitio, Fa_manual, Fv_manual):
    """Interpolación lineal de factores de sitio ASCE 7-16"""
    Sitio = Sitio.upper().strip()
    if Sitio in ['E', 'F']: return Fa_manual, Fv_manual
    
    Ss_pts = np.array([0.25, 0.50, 0.75, 1.00, 1.25, 1.50])
    S1_pts = np.array([0.10, 0.20, 0.30, 0.40, 0.50, 0.60])
    
    tablas = {
        'A': {'Fa': [0.8]*6, 'Fv': [0.8]*6},
        'B': {'Fa': [0.9]*6, 'Fv': [0.8]*6},
        'C': {'Fa': [1.3, 1.3, 1.2, 1.2, 1.2, 1.2], 'Fv': [1.5, 1.5, 1.5, 1.5, 1.5, 1.4]},
        'D': {'Fa': [1.6, 1.4, 1.2, 1.1, 1.0, 1.0], 'Fv': [2.4, 2.2, 2.0, 1.9, 1.8, 1.7]}
    }
    
    if Sitio not in tablas: return 1.0, 1.0
    Fa_row, Fv_row = tablas[Sitio]['Fa'], tablas[Sitio]['Fv']
    
    Ss_c = np.clip(Ss, Ss_pts[0], Ss_pts[-1])
    S1_c = np.clip(S1, S1_pts[0], S1_pts[-1])
    
    return np.interp(Ss_c, Ss_pts, Fa_row), np.interp(S1_c, S1_pts, Fv_row)

def ensamble_global(K_glob, n1, n2, E, I, A, Len, ang):
    """Ensamble matricial 2D"""
    k_val = E * I / (Len**3)
    a_val = E * A / Len
    ke = np.array([
        [a_val, 0, 0, -a_val, 0, 0],
        [0, 12*k_val, 6*k_val*Len, 0, -12*k_val, 6*k_val*Len],
        [0, 6*k_val*Len, 4*k_val*Len**2, 0, -6*k_val*Len, 2*k_val*Len**2],
        [-a_val, 0, 0, a_val, 0, 0],
        [0, -12*k_val, -6*k_val*Len, 0, 12*k_val, -6*k_val*Len],
        [0, 6*k_val*Len, 2*k_val*Len**2, 0, -6*k_val*Len, 4*k_val*Len**2]
    ])
    rad = np.radians(ang); c, s = np.cos(rad), np.sin(rad)
    T = np.array([[c, s, 0, 0, 0, 0], [-s, c, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0],
                  [0, 0, 0, c, s, 0], [0, 0, 0, -s, c, 0], [0, 0, 0, 0, 0, 1]])
    ke_g = T.T @ ke @ T
    idx = np.array([(n1-1)*3, (n1-1)*3+1, (n1-1)*3+2, (n2-1)*3, (n2-1)*3+1, (n2-1)*3+2])
    for i in range(6):
        for j in range(6): K_glob[idx[i], idx[j]] += ke_g[i, j]
    return K_glob

# --- INTERFAZ ---
st.title("Diseño Sismico Estructural (ASCE 7-16)")

col_input, col_main = st.columns([1, 2.5])

with col_input:
    st.header("Parametros")
    with st.container(border=True):
        st.subheader("1. Sismicidad")
        Ss = st.number_input("Ss:", value=1.2)
        S1 = st.number_input("S1:", value=1.0)
        Sitio = st.selectbox("Sitio:", ['A', 'B', 'C', 'D', 'E', 'F'], index=3)
        TL = st.number_input("TL (s):", value=8.0)
        
        st.divider()
        st.subheader("2. Geometria")
        nP = st.number_input("Pisos:", value=6)
        nV = st.number_input("Vanos:", value=2)
        H = st.number_input("H piso (m):", value=3.5)
        L = st.number_input("L vano (m):", value=5.0)
        
        st.divider()
        st.subheader("3. Material")
        E = st.number_input("E (Pa):", value=2.15e11)
        m_nudo = st.number_input("Masa nudo (kg):", value=20000.0)
        zeta = st.number_input("Zeta:", value=0.05)
        
        st.write("**Secciones (m)**")
        c1, c2 = st.columns(2)
        bc, hc = c1.number_input("b Col", 0.45), c2.number_input("h Col", 0.45)
        v1, v2 = st.columns(2)
        bv, hv = v1.number_input("b Vig", 0.30), v2.number_input("h Vig", 0.40)
        
        btn = st.button("CALCULAR FUERZAS", type="primary", use_container_width=True)

with col_main:
    if btn:
        # --- CÁLCULOS INICIALES ---
        Fa, Fv = obtenerFaFv_ASCE(Ss, S1, Sitio, 1.3, 1.8)
        SMS, SM1 = Fa*Ss, Fv*S1
        SDS, SD1 = (2/3)*SMS, (2/3)*SM1
        Ts = SD1/SDS; T0 = 0.2*Ts
        
        Ic, Ac = (bc*hc**3)/12, bc*hc
        Iv, Av = (bv*hv**3)/12, bv*hv
        nX, nY = nV + 1, nP + 1
        GDL = (nX * nY) * 3
        K, M = np.zeros((GDL, GDL)), np.zeros((GDL, GDL))
        
        # --- ENSAMBLE Y DIBUJO ---
        fig_frame, ax_f = plt.subplots(figsize=(4, 6)) 
        
        total_nudos_con_masa = 0
        
        for j in range(1, nY + 1):
            for i in range(1, nX + 1):
                n1 = (j-1)*nX + i
                x1, y1 = (i-1)*L, (j-1)*H
                
                # Nudos y Masas
                if j > 1: # Solo pisos superiores tienen masa
                    idx_m = (n1-1)*3
                    M[idx_m, idx_m] = m_nudo
                    M[idx_m+1, idx_m+1] = m_nudo
                    # Masas como círculos
                    ax_f.plot(x1, y1, 'ko', markersize=6, zorder=10) 
                    total_nudos_con_masa += 1
                else:
                    # Apoyos
                    ax_f.plot(x1, y1, 'ks', markersize=8, zorder=10)

                # Elementos
                if j < nY: # Columnas
                    n2 = n1 + nX
                    K = ensamble_global(K, n1, n2, E, Ic, Ac, H, 90)
                    ax_f.plot([x1, x1], [y1, y1+H], 'b-', lw=2)
                if i < nX and j > 1: # Vigas
                    n2 = n1 + 1
                    K = ensamble_global(K, n1, n2, E, Iv, Av, L, 0)
                    ax_f.plot([x1, x1+L], [y1, y1], 'r-', lw=2)

        # --- ANÁLISIS DINÁMICO ---
        gdl_libres = np.arange(nX * 3, GDL)
        Kr, Mr = K[np.ix_(gdl_libres, gdl_libres)], M[np.ix_(gdl_libres, gdl_libres)]
        vals, _ = eig(Kr, Mr)
        w2_sorted = np.sort(np.real(vals))
        T1 = 2 * np.pi / np.sqrt(w2_sorted[0])
        T2 = 2 * np.pi / np.sqrt(w2_sorted[1])
        
        # Rayleigh
        w1, w2r = 2*np.pi/T1, 2*np.pi/T2
        coeffs = np.linalg.solve([[1/(2*w1), w1/2], [1/(2*w2r), w2r/2]], [zeta, zeta])

        # --- CÁLCULO DE PESO Y CORTANTE BASAL (SOLO TONELADAS) ---
        masa_total_kg = total_nudos_con_masa * m_nudo
        peso_total_ton = masa_total_kg / 1000         # Convertir a Toneladas
        
        # Sa de diseño para T1
        T0safe = max(T0, 1e-6)
        if T1 <= T0: Sa_d = SDS*(0.4 + 0.6*(T1/T0safe))
        elif T1 <= Ts: Sa_d = SDS
        elif T1 <= TL: Sa_d = SD1/T1
        else: Sa_d = (SD1*TL)/(T1**2)
        
        # Cortante V = Sa * W (donde W está en Toneladas -> V sale en Toneladas)
        cortante_basal_ton = Sa_d * peso_total_ton 

        # --- RESULTADOS GRÁFICOS ---
        c_res1, c_res2 = st.columns(2)
        
        with c_res1:
            st.subheader("Modelo Estructural")
            ax_f.set_title(f"Masa Total: {peso_total_ton:.1f} Ton", fontsize=10)
            ax_f.set_aspect('equal')
            ax_f.grid(True, linestyle='--', alpha=0.7) # GRILLA ACTIVADA
            ax_f.margins(0.1)
            # ax_f.axis('off') # Comentado para ver los ejes con la grilla
            st.pyplot(fig_frame)

        with c_res2:
            st.subheader("Espectro de Diseno")
            # Gráfica Espectro
            T_vec = np.linspace(0.01, 6, 200); Sa_vec = []
            for t in T_vec:
                if t <= T0: Sa_vec.append(SDS*(0.4 + 0.6*(t/T0safe)))
                elif t <= Ts: Sa_vec.append(SDS)
                elif t <= TL: Sa_vec.append(SD1/t)
                else: Sa_vec.append((SD1*TL)/(t**2))
            
            fig_s, ax_s = plt.subplots(figsize=(5, 4))
            ax_s.plot(T_vec, Sa_vec, 'k-', lw=1.5, label="ASCE 7-16")
            ax_s.scatter(T1, Sa_d, c='red', s=80, zorder=5, label=f"T1 ({T1:.2f}s)")
            ax_s.set_xlabel("Periodo (s)"); ax_s.set_ylabel("Sa (g)")
            ax_s.grid(True, linestyle='--', alpha=0.7) # GRILLA ACTIVADA
            ax_s.legend()
            st.pyplot(fig_s)

            # --- TABLA DE RESULTADOS FINALES ---
            st.divider()
            st.markdown("### Resultados Estructurales")
            
            # Métricas grandes
            m1, m2, m3 = st.columns(3)
            m1.metric("Peso Total (W)", f"{peso_total_ton:.1f} Ton")
            m2.metric("Sa Diseno", f"{Sa_d:.3f} g")
            # Aquí mostramos el cortante SOLO en Toneladas
            m3.metric("Cortante Basal (V)", f"{cortante_basal_ton:.2f} Ton")
            
            st.info(f"""
            **Detalle de Calculo:**
            * Masa Total = {masa_total_kg:.0f} kg
            * Periodo T1 = {T1:.4f} s
            * Coef. Rayleigh: Alpha={coeffs[0]:.4f}, Beta={coeffs[1]:.4f}
            """)

    else:
        st.info("Ingresa los datos y presiona CALCULAR FUERZAS.")