// Mide la limpieza de la página «Resumen de expediente» contra las 600 oraciones de test.
//
//   1. python pruebas/exportar_test_navegador.py      (genera web_estatica/test_etiquetado.json)
//   2. python -m http.server 8765 --directory web_estatica   y abrir http://localhost:8765
//   3. cuando diga «Listo», pegar este archivo en la consola del navegador.
//
// F1 estricto por palabras (igual que el notebook): modelo solo, modelo + limpieza y cada regla apagada.
// También lista las negaciones detectadas, para revisarlas a mano (el dataset no las etiqueta).
(async () => {
  const casos = await (await fetch("test_etiquetado.json")).json();
  const REGLAS = ["fusionar", "encabezados", "enumeraciones", "prefijos", "cortas", "vacias", "tipo"];
  const crudas = [];
  for (const c of casos) {
    const texto = c.tokens.join(" ");
    crudas.push({ texto, ents: (await MedExtract.analizar(texto, ["apf3"])).resultados[0].entidades });
  }
  const palabraDe = (inicios, pos) => { let k = 0; while (k + 1 < inicios.length && inicios[k + 1] <= pos) k++; return k; };
  const medir = (fn) => {
    const R = new Set(), P = new Set();
    casos.forEach((c, n) => {
      const inicios = []; let pos = 0;
      for (const t of c.tokens) { inicios.push(pos); pos += t.length + 1; }
      c.entidades.forEach(([t, i, f]) => R.add(`${n}|${t}|${i}|${f}`));
      fn(crudas[n]).forEach((e) => P.add(`${n}|${e.tipo}|${palabraDe(inicios, e.inicio)}|${palabraDe(inicios, e.fin - 1)}`));
    });
    const fila = {};
    for (const tipo of ["PROBLEM", "TREATMENT", "TEST", "MICRO"]) {
      const r = [...R].filter((x) => tipo === "MICRO" || x.split("|")[1] === tipo);
      const p = [...P].filter((x) => tipo === "MICRO" || x.split("|")[1] === tipo);
      const tp = p.filter((x) => R.has(x)).length;
      const pr = tp / (p.length || 1), rc = tp / (r.length || 1);
      fila[tipo] = +(2 * pr * rc / ((pr + rc) || 1)).toFixed(3);
    }
    return fila;
  };
  const res = { "modelo solo": medir((x) => x.ents), "modelo + limpieza": medir((x) => posprocesar(x.texto, x.ents)) };
  for (const r of REGLAS) res["sin " + r] = medir((x) => posprocesar(x.texto, x.ents, { [r]: false }));
  console.table(res);

  const negadas = [];
  crudas.forEach((x) => {
    const ents = posprocesar(x.texto, x.ents);
    ents.forEach((e) => { if (estaNegado(x.texto, e, ents)) negadas.push(`[${e.tipo}] ${e.texto}  <=  ${x.texto}`); });
  });
  console.log(`${negadas.length} negaciones detectadas:\n` + negadas.join("\n"));
})();
