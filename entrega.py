# =====================================================
# 🐜 Simulación Avanzada de Colonia de Hormigas
# + Integración automática con SQLite + LangChain (GPT-4o)
# =====================================================

# --- Librerías principales de la simulación ---
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Rectangle
import random
import csv
import os
import time
from datetime import datetime

# --- Librerías para la integración con LangChain (se usan al final) ---
# No hace falta importarlas hasta que la simulación termine, pero las importamos arriba
# para que el script sea autocontenido.
try:
    from sqlalchemy import create_engine
    from langchain_community.utilities import SQLDatabase
    from langchain_community.agent_toolkits import create_sql_agent
    from langchain_openai import ChatOpenAI
    from dotenv import load_dotenv
    import pandas as pd
except Exception:
    # Si estamos en un entorno sin estas librerías, las importaremos más tarde y avisaremos.
    pass

# -------------------------
# Configuración global
# -------------------------
ANCHO, ALTO = 60, 60
NUM_HORMIGAS = 80
TASA_DIFUSION = 0.2
TASA_EVAPORACION = 0.98

# Rutas donde se guardarán los CSV
# Compatibilidad con Colab (__file__ no existe)
try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except Exception:
    BASE_DIR = os.getcwd()

CARPETA_DATOS = os.path.join(BASE_DIR, "datos")
RUTA_CSV = os.path.join(CARPETA_DATOS, "datos_simulacion.csv")
RUTA_CSV_HORMIGAS = os.path.join(CARPETA_DATOS, "estadisticas_hormigas.csv")
RUTA_CSV_TIEMPO_REAL = os.path.join(CARPETA_DATOS, "metricas_tiempo_real.csv")

# -------------------------
# Parches (celdas del mundo)
# -------------------------
class Parche:
    def __init__(self):
        self.feromona = 0.0
        self.comida = 0
        self.nido = False
        self.rastro_nido = 0
        self.numero_fuente = 0

# -------------------------
# Hormiga
# -------------------------
class Hormiga:
    contador_id = 0
    
    def __init__(self, modelo, pos):
        self.id = Hormiga.contador_id
        Hormiga.contador_id += 1
        self.modelo = modelo
        self.pos = pos
        self.lleva_comida = False
        
        # Estadísticas individuales
        self.comida_recolectada = 0
        self.distancia_recorrida = 0
        self.viajes_completados = 0
        self.tiempo_buscando = 0
        self.tiempo_regresando = 0
        self.comida_por_fuente = {1: 0, 2: 0, 3: 0}
        self.fuente_actual = 0

    def paso(self):
        x, y = self.pos
        parche = self.modelo.grid[x, y]

        if not self.lleva_comida:
            self.tiempo_buscando += 1
            if parche.comida > 0:
                self.lleva_comida = True
                parche.comida -= 1
                self.comida_recolectada += 1
                self.fuente_actual = parche.numero_fuente
                self.comida_por_fuente[parche.numero_fuente] += 1
                self.volver()
            else:
                if 0.05 <= parche.feromona < 2:
                    self.subir_rastro(lambda p: p.feromona)
                else:
                    self.movimiento_aleatorio()
        else:
            self.tiempo_regresando += 1
            if parche.nido:
                self.lleva_comida = False
                self.viajes_completados += 1
                self.fuente_actual = 0
                self.volver()
            else:
                parche.feromona += 60
                self.subir_rastro(lambda p: p.rastro_nido)

    def movimiento_aleatorio(self):
        dx, dy = random.choice([(1,0),(-1,0),(0,1),(0,-1)])
        self.mover(dx, dy)

    def mover(self, dx, dy):
        self.distancia_recorrida += 1
        x, y = self.pos
        nueva_pos = ((x + dx) % ANCHO, (y + dy) % ALTO)
        self.pos = nueva_pos

    def volver(self):
        dx, dy = random.choice([(1,0),(-1,0),(0,1),(0,-1)])
        self.mover(dx, dy)

    def subir_rastro(self, funcion_rastro):
        direcciones = [(0,1),(1,0),(-1,0),(0,-1)]
        mejor_dir = None
        mejor_val = -1
        for dx, dy in direcciones:
            nx, ny = (self.pos[0]+dx) % ANCHO, (self.pos[1]+dy) % ALTO
            val = funcion_rastro(self.modelo.grid[nx, ny])
            if val > mejor_val:
                mejor_val = val
                mejor_dir = (dx, dy)
        if mejor_dir:
            self.mover(*mejor_dir)
    
    def obtener_eficiencia(self):
        if self.distancia_recorrida == 0:
            return 0
        return self.comida_recolectada / self.distancia_recorrida #calculo de eficiencia
    
    def obtener_estado(self):
        return "Regresando" if self.lleva_comida else "Buscando"

# -------------------------
# Modelo de Colonia
# -------------------------
class ColoniaHormigas:
    def __init__(self):
        self.grid = np.array([[Parche() for _ in range(ALTO)] for _ in range(ANCHO)])
        self.hormigas = []
        self.paso_actual = 0
        self.tiempo_inicio = time.time()
        self.comida_inicial = 0
        self.configurar_parches()
        self.configurar_hormigas()

    def configurar_parches(self):
        centro = (ANCHO//2, ALTO//2)

        for x in range(ANCHO):
            for y in range(ALTO):
                parche = self.grid[x,y]
                if np.sqrt((x-centro[0])**2 + (y-centro[1])**2) < 5:
                    parche.nido = True
                parche.rastro_nido = max(0, 200 - int(np.sqrt((x-centro[0])**2 + (y-centro[1])**2)))

        fuentes_comida = [  #3 fuentes
            (int(0.6*ANCHO), ALTO//2, 1), 
            (int(0.2*ANCHO), int(0.2*ALTO), 2),
            (int(0.2*ANCHO), int(0.8*ALTO), 3)
        ]
        for fx, fy, num in fuentes_comida:
            for x in range(ANCHO):
                for y in range(ALTO):
                    if np.sqrt((x-fx)**2 + (y-fy)**2) < 5:
                        parche = self.grid[x,y]
                        parche.comida = random.choice([1,2])
                        parche.numero_fuente = num
                        self.comida_inicial += parche.comida

    def configurar_hormigas(self):
        centro = (ANCHO//2, ALTO//2)
        for _ in range(NUM_HORMIGAS):
            hormiga = Hormiga(self, centro)
            self.hormigas.append(hormiga)

    def paso(self):
        self.paso_actual += 1
        for hormiga in self.hormigas:
            hormiga.paso()
        self.evapora_y_diffunde()

    def evapora_y_diffunde(self):
        nueva_grid = np.array([[Parche() for _ in range(ALTO)] for _ in range(ANCHO)])
        for x in range(ANCHO):
            for y in range(ALTO):
                p = self.grid[x,y]
                npache = Parche()
                npache.__dict__.update(p.__dict__)
                npache.feromona *= TASA_EVAPORACION

                vecinos = [(x,y)]
                for dx, dy in [(-1,0),(1,0),(0,-1),(0,1)]:
                    nx, ny = (x+dx)%ANCHO, (y+dy)%ALTO
                    vecinos.append((nx,ny))
                promedio = sum(self.grid[nx,ny].feromona for nx,ny in vecinos)/len(vecinos)
                npache.feromona = (npache.feromona + TASA_DIFUSION*promedio)/(1+TASA_DIFUSION)

                nueva_grid[x,y] = npache
        self.grid = nueva_grid
    
    def obtener_top_hormigas(self, n=10):
        return sorted(self.hormigas, key=lambda h: h.comida_recolectada, reverse=True)[:n]
    
    def guardar_estadisticas_hormigas(self): #guardar en el csv
        with open(RUTA_CSV_HORMIGAS, mode="w", newline="", encoding='utf-8') as file:
            writer = csv.writer(file)
            writer.writerow([
                "ID_Hormiga", "Ranking", "Comida_Total", "Viajes_Completos", 
                "Distancia_km", "Eficiencia", "Tiempo_Buscando_min", 
                "Tiempo_Regresando_min", "Fuente_1", "Fuente_2", 
                "Fuente_3", "Fuente_Favorita", "Productividad"
            ])
            
            hormigas_ordenadas = sorted(self.hormigas, key=lambda h: h.comida_recolectada, reverse=True)
            
            for ranking, h in enumerate(hormigas_ordenadas, 1):
                ratio = h.tiempo_buscando / max(1, h.tiempo_regresando)
                fuente_fav = max(h.comida_por_fuente.items(), key=lambda x: x[1])[0]
                productividad = "⭐⭐⭐" if ranking <= 10 else "⭐⭐" if ranking <= 30 else "⭐"
                
                writer.writerow([
                    f"H{h.id:03d}", ranking, h.comida_recolectada, h.viajes_completados,
                    round(h.distancia_recorrida / 1000, 3), round(h.obtener_eficiencia(), 6),
                    round(h.tiempo_buscando / 60, 2), round(h.tiempo_regresando / 60, 2),
                    h.comida_por_fuente[1], h.comida_por_fuente[2],
                    h.comida_por_fuente[3], f"Fuente_{fuente_fav}", productividad
                ])
    
    def obtener_metricas(self):
        hormigas_buscando = sum(1 for h in self.hormigas if not h.lleva_comida)
        hormigas_regresando = NUM_HORMIGAS - hormigas_buscando
        comida_total = sum(h.comida_recolectada for h in self.hormigas)
        distancia_promedio = np.mean([h.distancia_recorrida for h in self.hormigas])
        eficiencia_promedio = np.mean([h.obtener_eficiencia() for h in self.hormigas if h.distancia_recorrida > 0])
        
        return {
            'buscando': hormigas_buscando,
            'regresando': hormigas_regresando,
            'comida_total': comida_total,
            'distancia_promedio': distancia_promedio,
            'eficiencia_promedio': eficiencia_promedio
        }

# -------------------------
# CSV y Animación
# -------------------------
os.makedirs(os.path.dirname(RUTA_CSV), exist_ok=True)

# CSV principal
csv_file = open(RUTA_CSV, mode="w", newline="", encoding='utf-8')
writer = csv.writer(csv_file)
writer.writerow([
    "Paso", "Timestamp", "Hormigas_Buscando", "Hormigas_Regresando", 
    "Comida_en_Campo", "Comida_Recolectada", "Progreso_%", 
    "Feromona_Promedio", "Tiempo_Real_seg", "Velocidad_Recoleccion"
])

# CSV tiempo real
csv_tiempo_real = open(RUTA_CSV_TIEMPO_REAL, mode="w", newline="", encoding='utf-8')
writer_tiempo_real = csv.writer(csv_tiempo_real)
writer_tiempo_real.writerow([
    "Paso", "Hormigas_Activas", "Distancia_Promedio", 
    "Eficiencia_Colonia", "Top1_Comida", "Top1_ID"
])

def actualizar(frame, modelo, mat, ax, texto_stats, texto_top):
    modelo.paso()

    # Métricas
    metricas = modelo.obtener_metricas()
    comida_restante = sum(p.comida for fila in modelo.grid for p in fila)
    feromona_promedio = np.mean([[p.feromona for p in fila] for fila in modelo.grid])
    comida_recolectada = metricas['comida_total']
    progreso = 100 * (1 - comida_restante / max(1, modelo.comida_inicial))
    tiempo_transcurrido = time.time() - modelo.tiempo_inicio
    velocidad = comida_recolectada / max(1, tiempo_transcurrido)
    
    # Guardar en CSV principal
    writer.writerow([
        frame, datetime.now().strftime("%H:%M:%S"), 
        metricas['buscando'], metricas['regresando'],
        comida_restante, comida_recolectada,
        round(progreso, 2), round(feromona_promedio, 2), 
        round(tiempo_transcurrido, 2), round(velocidad, 3)
    ])
    
    # Guardar métricas tiempo real cada 10 pasos
    if frame % 10 == 0:
        top1 = modelo.obtener_top_hormigas(1)[0]
        writer_tiempo_real.writerow([
            frame, NUM_HORMIGAS, round(metricas['distancia_promedio'], 2),
            round(metricas['eficiencia_promedio'], 6),
            top1.comida_recolectada, f"H{top1.id:03d}"
        ])

    # Detener si ya no queda comida
    if comida_restante <= 0:
        tiempo_total = time.time() - modelo.tiempo_inicio
        print(f"\n{'='*70}")
        print(f"✅ SIMULACIÓN COMPLETADA CON ÉXITO")
        print(f"{'='*70}")
        print(f"📊 Estadísticas Finales:")
        print(f"   • Pasos totales: {frame}")
        print(f"   • Tiempo real: {tiempo_total:.2f} segundos ({tiempo_total/60:.2f} minutos)")
        print(f"   • Comida recolectada: {comida_recolectada}/{modelo.comida_inicial} unidades")
        print(f"   • Velocidad promedio: {velocidad:.3f} unidades/seg")
        print(f"   • Distancia total: {sum(h.distancia_recorrida for h in modelo.hormigas):,} pasos")
        print(f"   • Eficiencia colonia: {metricas['eficiencia_promedio']:.6f}")
        
        modelo.guardar_estadisticas_hormigas()
        
        top_hormigas = modelo.obtener_top_hormigas(10)
        print(f"\n🏆 TOP 10 HORMIGAS - HALL OF FAME:")
        print(f"{'Pos':<5} {'ID':<8} {'🍃Comida':<10} {'🚀Viajes':<10} {'⚡Efic.':<12} {'📏Dist.':<12}")
        print(f"{'-'*65}")
        for i, h in enumerate(top_hormigas, 1):
            medalla = "🥇" if i == 1 else "🥈" if i == 2 else "🥉" if i == 3 else f"{i:2d}."
            print(f"{medalla:<5} H{h.id:03d}    {h.comida_recolectada:<10} {h.viajes_completados:<10} "
                  f"{h.obtener_eficiencia():<12.6f} {h.distancia_recorrida:<12,}")
        
        print(f"\n📁 Archivos generados exitosamente:")
        print(f"   ✓ {RUTA_CSV}")
        print(f"   ✓ {RUTA_CSV_HORMIGAS}")
        print(f"   ✓ {RUTA_CSV_TIEMPO_REAL}")
        print(f"{'='*70}\n")
        
        # Cerrar archivos CSV
        try:
            csv_file.close()
        except Exception:
            pass
        try:
            csv_tiempo_real.close()
        except Exception:
            pass
        
        # Guardar CSV hormigas ya se hizo en guardar_estadisticas_hormigas()
        plt.close()
        return [mat]

    # Visualización
    img = np.zeros((ANCHO, ALTO, 3))
    for x in range(ANCHO):
        for y in range(ALTO):
            parche = modelo.grid[x,y]
            if parche.nido:
                img[x,y] = [0.6,0.0,0.6]
            elif parche.comida > 0:
                if parche.numero_fuente == 1:
                    img[x,y] = [0.0,1.0,1.0]
                elif parche.numero_fuente == 2:
                    img[x,y] = [0.5,0.8,1.0]
                else:
                    img[x,y] = [0.0,0.0,1.0]
            else:
                norm_val = min(1.0, parche.feromona/50)
                img[x,y] = [0.0, norm_val, 0.0]

    for hormiga in modelo.hormigas:
        x,y = hormiga.pos
        if hormiga.lleva_comida:
            img[x,y] = [1.0,0.5,0.0]
        else:
            img[x,y] = [1.0,0.0,0.0]

    mat.set_data(img)
    
    # Actualizar estadísticas en tiempo real
    texto_stats.set_text(
        f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        f"📊 MÉTRICAS EN TIEMPO REAL - PASO {frame}\n"
        f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        f"🐜 Hormigas Activas:\n"
        f"   🔍 Buscando: {metricas['buscando']:2d}  |  🏠 Regresando: {metricas['regresando']:2d}\n\n"
        f"🍃 Recursos:\n"
        f"   Recolectado: {comida_recolectada:3d}  |  Restante: {comida_restante:3d}\n"
        f"   Progreso: {progreso:5.1f}%  {'█' * int(progreso/5)}\n\n"
        f"⚡ Rendimiento:\n"
        f"   Velocidad: {velocidad:.3f} u/s\n"
        f"   Eficiencia: {metricas['eficiencia_promedio']:.6f}\n"
        f"   Dist. Promedio: {metricas['distancia_promedio']:.0f}\n\n"
        f"🧪 Feromonas: {feromona_promedio:.2f}\n"
        f"⏱️  Tiempo: {tiempo_transcurrido:.1f}s"
    )
    
    # Actualizar TOP 10
    for txt in ax.texts:
        txt.remove()
    
    top_10 = modelo.obtener_top_hormigas(10)
    top_text = "━━━━━━━━━━━━━━━━━━━━━━━━━━\n🏆 TOP 10 PRODUCTIVAS\n━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
    
    for i, h in enumerate(top_10, 1):
        medalla = "🥇" if i == 1 else "🥈" if i == 2 else "🥉" if i == 3 else f"{i:2d}"
        estado_emoji = "🏠" if h.lleva_comida else "🔍"
        top_text += f"{medalla} H{h.id:03d} {estado_emoji} {h.comida_recolectada:2d}🍃 E:{h.obtener_eficiencia():.4f}\n"
    
    texto_top.set_text(top_text)
    
    # Etiquetar hormigas TOP en el mapa
    for i, hormiga in enumerate(top_10, 1):
        x, y = hormiga.pos
        color = '#FFD700' if i == 1 else '#C0C0C0' if i == 2 else '#CD7F32' if i == 3 else '#FFFF00'
        ax.text(y, x, f"{i}", 
               color='black', 
               fontsize=8, 
               fontweight='bold',
               ha='center', 
               va='center',
               bbox=dict(boxstyle='circle,pad=0.3', 
                       facecolor=color, 
                       edgecolor='white', 
                       linewidth=2,
                       alpha=0.9))
    
    return [mat]

# -------------------------
# Bloque principal
# -------------------------
if __name__ == "__main__":
    print(f"\n{'='*70}")
    print(f"🐜 SIMULACIÓN AVANZADA DE COLONIA DE HORMIGAS")
    print(f"{'='*70}")
    print(f"⚙️  Configuración:")
    print(f"   • Grid: {ANCHO}x{ALTO} celdas")
    print(f"   • Población: {NUM_HORMIGAS} hormigas")
    print(f"   • Evaporación: {TASA_EVAPORACION} | Difusión: {TASA_DIFUSION}")
    print(f"   • Visualización: TOP 10 etiquetadas en tiempo real")
    print(f"{'='*70}\n")
    
    colonia = ColoniaHormigas()
    print(f"🍃 Recursos disponibles: {colonia.comida_inicial} unidades")
    print(f"🎬 Iniciando simulación...\n")
    
    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(1, 3, width_ratios=[2, 1, 1], wspace=0.3)
    
    # Panel principal
    ax = fig.add_subplot(gs[0])
    ax.set_title("🐜 Simulación de Colonia de Hormigas\nTOP 10 en Tiempo Real", 
                fontsize=12, fontweight='bold', pad=10)
    ax.axis('off')
    img = np.zeros((ANCHO, ALTO, 3))
    mat = ax.imshow(img, interpolation="nearest")
    
    # Panel de estadísticas
    ax_stats = fig.add_subplot(gs[1])
    ax_stats.axis('off')
    texto_stats = ax_stats.text(0.05, 0.95, '', fontsize=9, verticalalignment='top',
                                fontfamily='monospace',
                                bbox=dict(boxstyle='round', facecolor='#1a1a1a', 
                                         edgecolor='#00ff00', linewidth=2, alpha=0.9),
                                color='#00ff00')
    
    # Panel TOP 10
    ax_top = fig.add_subplot(gs[2])
    ax_top.axis('off')
    texto_top = ax_top.text(0.05, 0.95, '', fontsize=9, verticalalignment='top',
                           fontfamily='monospace',
                           bbox=dict(boxstyle='round', facecolor='#1a1a1a',
                                    edgecolor='#FFD700', linewidth=2, alpha=0.9),
                           color='#FFD700')
    
    fig.patch.set_facecolor('#0a0a0a')
    
    ani = animation.FuncAnimation(fig, actualizar, fargs=(colonia, mat, ax, texto_stats, texto_top),
                                  interval=100, blit=False, cache_frame_data=False)
    plt.show()

    # -------------------------
    # Integración LangChain (se ejecuta una vez la ventana de la simulación se cierre)
    # -------------------------
    # Cerrar los archivos CSV si aún están abiertos (por si la simulación no llegó a condición final)
    try:
        csv_file.flush()
        csv_file.close()
    except Exception:
        pass
    try:
        csv_tiempo_real.flush()
        csv_tiempo_real.close()
    except Exception:
        pass

    # Intentar crear el agente usando los datos generados
    try:
        print("\n🔗 Iniciando integración con SQLite + LangChain...")

        # Importar aquí para capturar errores si no hay librerías
        from sqlalchemy import create_engine
        from langchain_community.utilities import SQLDatabase
        from langchain_community.agent_toolkits import create_sql_agent
        from langchain_openai import ChatOpenAI
        from dotenv import load_dotenv
        import pandas as pd

        # Cargar variables de entorno
        openai_key = "" #Colocar apiKey


        if not openai_key:
            print("⚠️ No se encontró la variable OPENAI_API_KEY en el archivo .env. "
                  "La integración con GPT no será posible hasta que añadas la clave.")
        else:
            # Cargar CSV generado por la simulación
            if not os.path.exists(RUTA_CSV_HORMIGAS):
                print(f"❌ No se encontró el CSV de la simulación en {RUTA_CSV_HORMIGAS}.")
            else:
                df = pd.read_csv(RUTA_CSV_HORMIGAS)
                print(f"📂 CSV cargado correctamente ({len(df)} filas)")

                # Crear base de datos SQLite en la carpeta base
                ruta_db = os.path.join(BASE_DIR, "simulacion.db")
                engine = create_engine(f"sqlite:///{ruta_db}")
                df.to_sql("SimulacionHormigas", engine, if_exists="replace", index=False)
                print(f"💾 Datos guardados en la base de datos '{ruta_db}' (tabla: SimulacionHormigas)")

                # Conectar LangChain con la base de datos
                db = SQLDatabase(engine=engine)
                llm = ChatOpenAI(model_name="gpt-4o", temperature=0, openai_api_key=openai_key)

                # Crear agente SQL
                agent_executor = create_sql_agent(
                    llm=llm,
                    db=db,
                    agent_type="openai-tools",
                    verbose=True
                )

                print("\n🤖 Agente SQL listo. Puedes hacer preguntas en lenguaje natural sobre los datos.")
                print("   (Escribe 'exit' para terminar la sesión interactiva.)\n")

                # Ejemplo: una consulta automática para verificar
                try:
                    example_q = "¿Cuál fue el promedio de la columna Velocidad_Recoleccion?"
                    print(f"Ejemplo de consulta: {example_q}")
                    response = agent_executor.invoke({"input": example_q})
                    print("🧮 Respuesta del agente:", response.get("output", response))
                except Exception as e:
                    print("⚠️ Error al ejecutar la consulta de ejemplo:", e)

                # Sesión interactiva simple
                while True:
                    try:
                        q = input("\n🌐 Pregunta al agente (o 'exit'): ").strip()
                    except Exception:
                        # En entornos sin stdin, salimos
                        print("\n(Entrada no disponible en este entorno — sesión interactiva cancelada.)")
                        break
                    if q.lower() in ("exit", "salir", "quit"):
                        print("🔚 Sesión finalizada.")
                        break
                    if not q:
                        continue
                    try:
                        resp = agent_executor.invoke({"input": q})
                        salida = resp.get("output", resp)
                        print("\n🟦 Respuesta del agente:\n", salida)
                    except Exception as e:
                        print("❌ Error al consultar al agente:", e)

    except Exception as e:
        print("❌ No se pudo inicializar la integración con LangChain/SQLAlchemy. Detalle:", e)

    print("\n✅ FIN DEL PROGRAMA")
