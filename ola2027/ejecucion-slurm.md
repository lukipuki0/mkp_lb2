# Cómo ejecutar 1.395 corridas de GWO-DE en Oceano

La campaña 27298 terminó en **1 h 19 min 30 s** porque Slurm ejecutó hasta 80 corridas independientes a la vez. Cada corrida mantuvo sus 1.000 generaciones en orden. La paralelización no redujo el presupuesto del algoritmo ni descartó semillas.

## Qué se midió

Slurm registró 80 CPU asignadas y estado `COMPLETED` (salida `0:0`) para 27298. La suma de los tiempos `elapsed_s` de `out/ola_27298/runs.csv` fue de 81,82 h. Dividida por las 1,325 h transcurridas equivale a unas 61,75 corridas simultáneas en promedio. **No es una aceleración medida contra una corrida serial**: los tiempos individuales se midieron bajo carga e incluyen la escritura de cada traza. La espera en la cola no forma parte del tiempo de ejecución.

| Campaña | Binarización | Generaciones | Evaluaciones por corrida |
|---|---|---:|---:|
| 27298 | Dos candidatos por operador | 1.000 | 120.030 |
| 27329 | Sigmoide, un candidato por operador | 1.000 | 60.030 |

El trabajo 27329 terminó en **41 min 22 s** (`COMPLETED`, `0:0`, 80 CPU), un 47,97 % menos de tiempo de ejecución que 27298. La suma de tiempos individuales fue de 44,23 h. Ambos trabajos usaron el mismo reparto; la segunda campaña realizó la mitad de evaluaciones por generación. No es una comparación de velocidad a igual presupuesto.

Ambas usan `inst_00` de `mknapcb1.txt` a `mknapcb9.txt`, semillas 1–31 y población 30. Cada combinación se ejecuta con cinco políticas: adaptativa completa, contador y ganancia, diagonal, explotación fija y exploración fija. En total: 9 × 31 × 5 = 1.395 corridas por campaña.

## Cómo se distribuye el trabajo

1. **Una reserva, dos nodos.** `sbatch` solicita 40 tareas por nodo, una CPU por tarea, un hilo por núcleo y 64 GB por nodo. `srun --cpu-bind=cores` lanza los 80 procesos. El límite solicitado de cuatro horas no es una predicción de duración.
2. **Las corridas largas se asignan primero.** El lanzador usa costes históricos relativos por archivo: `57, 144, 298, 61, 164, 302, 67, 152, 350`. Ordena los archivos de mayor a menor coste y asigna cada corrida al proceso con menor carga estimada acumulada. Cada proceso recibe entre 16 y 18 corridas. El reparto es estático: si un proceso termina antes no toma trabajo de otro. En 27329 se reutilizaron los pesos anteriores, no se recalibraron con sigmoide.
3. **Un proceso de Python por tarea de Slurm.** Cada proceso obtiene su grupo a partir de `SLURM_PROCID`, importa las bibliotecas una vez y reutiliza las instancias mediante `lru_cache`. Las semillas se fijan por corrida, no por proceso.
4. **Sin paralelismo anidado.** `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` y `NUMEXPR_NUM_THREADS` valen 1. Así las bibliotecas numéricas no compiten por las mismas CPU con sus propios grupos de hilos.
5. **Sin un CSV compartido durante el cálculo.** Cada proceso escribe su `rank_<id>.csv` y una traza NPZ comprimida por corrida. El NPZ se escribe primero como `.part` y luego se renombra. Al terminar `srun`, el proceso principal verifica las tareas de cada grupo y la existencia de las trazas antes de publicar `runs.csv`.

La duración total depende del proceso más lento, el arranque y la E/S. Con sigmoide hay menos reparaciones, pero siguen siendo 1.000 generaciones y observaciones del monitor. No se puede deducir que el tiempo se reduzca a la mitad.

## Comprobar una ejecución sin volver a enviarla

En Oceano, desde `/work/lucas.erazo/mkp_lb2`:

```bash
squeue -j 27329
sacct -X -j 27298,27329 -o JobID,State,ExitCode,Elapsed,AllocCPUS,Timelimit
tail -n 10 ola_sigmoid_1000_27329.log
cd resultados/ola_sigmoid_1000_27329
find . -maxdepth 1 -name '*.npz' | wc -l
wc -l runs.csv
sha256sum runs.csv run_ola_sigmoid_1000.sh
```

Una ejecución completa debe tener 1.395 NPZ, 1.396 líneas de CSV con cabecera y código `0:0`. Si el directorio todavía no existe, revisá el estado de la reserva. Si falta el CSV final, no interpretes los archivos parciales como una campaña completa.

El lanzador de 27329 se guardó en la raíz del proyecto remoto como `run_ola_sigmoid_1000.sh`. Al iniciar el cálculo se copia al directorio de resultados. SHA-256 del lanzador enviado: `e551f2defaf80d4a72749af45b46b316556286d4bdb4c9117f806d8f10699056`. En el entorno `mkp_env`, `bash run_ola_sigmoid_1000.sh --dry-run` valida el reparto y `bash run_ola_sigmoid_1000.sh --smoke` prueba las cinco políticas durante 60 generaciones sin reservar otra campaña. El comando de envío original fue `sbatch run_ola_sigmoid_1000.sh`; repetirlo crea un trabajo nuevo.

## Comparación con la campaña anterior

La inicialización cuesta 30 evaluaciones. Después, la versión anterior usa 120 por generación y la sigmoidal 60. Por tanto hay dos preguntas distintas:

- **Mismas iteraciones:** comparar las generaciones 1 a 1.000 de cada corrida.
- **Mismas evaluaciones:** comparar las primeras 500 generaciones anteriores con las generaciones pares 2 a 1.000 de la sigmoidal. Los 500 puntos comunes van de 150 a 60.030 evaluaciones. Esto permite calcular la media del gap (AUC normalizada discreta) sobre la misma grilla.

En ambos casos se comparan la misma política, instancia y semilla. Un gap menor indica mejor calidad. Las semillas no garantizan los mismos sorteos internos: cambian el muestreo, el dominio continuo y la cantidad de candidatos. El monitor cuenta generaciones, no evaluaciones. No atribuir cualquier diferencia exclusivamente a la forma de la función de transferencia.
