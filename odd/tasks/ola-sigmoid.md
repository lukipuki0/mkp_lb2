# OLA — campaña sigmoidal y comparación
Rama feature/ola-2027-analysis. Solo proyecto local y Oceano. Sin Overleaf.
## Specs
S1. «a ver lanza el expereimento al slurm me voy a dormir ademas ahcer un md de ocmo hicisre que sea tan rapido todas las ejecuciones» «1000 iteraciones» «avisame cuando ya este en el slurm»
S2. «ya ahora vas a quedar a cargo cuando esten los resultados los vas a comparar y me vas a decir es mejor, ademas los traes aca al pc pero no harascambios aloverleaf ok?»
## Tasks
T1 S1 Validar y enviar a Oceano, informar ID | inline | enviado 27329, operación externa
T2 S1 Documentar ejecución paralela | inline | verificado fef9c55
T3 S2 Descargar y validar resultados | inline | verificado, datos locales sin commit
T4 S2 Comparar con 27298 y comunicar resultado | inline | verificado, CSV local sin commit
## Log
L1 a ver lanza el expereimento al slurm me voy a dormir ademas ahcer un md de ocmo hicisre que sea tan rapido todas las ejecuciones
L2 1000 iteraciones
L3 ya ahora vas a quedar a cargo cuando esten los resultados los vas a comparar y me vas a decir es mejor, ademas los traes aca al pc pero no harascambios aloverleaf ok?
L4 avisame cuando ya este en el slurm
L5 Plan: <200 líneas locales, ask-on-risk. Validar operación y documentos con datos, sin cambios al motor. Comparación principal: gap final a 1000 generaciones y 60030 evaluaciones. AUC en grilla común por presupuesto. 5 políticas, 31 pares por instancia. Prueba local aprobada en 36 s tras corte a 25 s.
L6 Oceano aceptó 27329 tras --dry-run y --smoke. /work/lucas.erazo/mkp_lb2/run_ola_sigmoid_1000.sh, SHA256 e551f2defaf80d4a72749af45b46b316556286d4bdb4c9117f806d8f10699056. Job local job-52 espera COMPLETED y verifica SHA256 antes de instalar out/ola_sigmoid_27329. No reenviar.
L7 Corte dda377e..fef9c55: 51 líneas de documentación, verificados SHA y 81,819 h / 1,325 h = 61,75. Evaluación nativa no disponible por directorio OVERLEAF sin seguimiento. Sin publicación. Contrastes por política e instancia, diferencias pareadas de beneficio (positivo favorece sigmoide), Holm en 45 comparaciones para cada cruce métrica/horizonte. No seleccionar políticas según resultados.
L8 Slurm 27329 COMPLETED 0:0 00:41:22 80 CPU. 1397 archivos cotejados por SHA-256; runs.csv 05ebc7387859f8c61394136e213a38f4bbff94bc9578e9c5cbc91d566abed41f. 1395 trazas validadas con OFFSPRING=60 en memoria. Sin cambios a Overleaf.
L9 Comparación local out/ola_sigmoid_27329/comparacion_27298.csv: 180 filas únicas; en adaptativo la lineal gana en 9/9 para ambas métricas y horizontes tras Holm. Gap a 60030: 3,7881 vs 4,9166. Menor media descriptiva: exploración fija sigmoidal 3,06968. Cero vetos de 8836 elegibles y cero secuencias distintas en ambas ablaciones sigmoidales. Sin cambios en Overleaf.
