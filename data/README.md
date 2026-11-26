# Datos

Métricas de clase de Apache Ant (versiones 1.3, 1.4, 1.5, 1.6 y 1.7) del repositorio PROMISE,
en la copia pública *PROMISE-backup* (carpeta `bug-data/ant`).

Cada archivo tiene una fila por clase Java: su nombre (`name`), 20 métricas de código orientado a
objetos (WMC, DIT, NOC, CBO, RFC, LCOM, Ca, Ce, NPM, LCOM3, LOC, DAM, MOA, MFA, CAM, IC, CBM, AMC,
Max_CC y Avg_CC) y el número de defectos (`bug`). Una clase se considera defectuosa si `bug > 0`.

Los archivos se usan sin modificar. Sus huellas SHA-256 quedan registradas en cada ejecución
(`resultados/*/datos_resumen.csv`):

| Archivo | SHA-256 |
|---|---|
| ant-1.3.csv | c1785e910711ffc12c091ed9618f03d76d4a3ae039fece2a4b45ab9f4766bcde |
| ant-1.4.csv | bd6c4b7994d3e79f4a5170677e00a45505b3f7dd5a69118eb6abe5c262e77ea3 |
| ant-1.5.csv | a4ade5e382e81cbd991d97d7933dae2fcd3f598a4f9ed51f626c14a0967e5d57 |
| ant-1.6.csv | afd8e0b1b6c5cfbf51fb153468ff3c2e179c94d4b5fb8474810b2ae2cc7fe208 |
| ant-1.7.csv | 073f0aaace855d0beb739f6897313d15d68ac11b3057d226b2b4209566ee0a2c |
