/* Classificador de campanhas: random forest sobre pedaços de 2 a 5 caracteres do nome (TF-IDF),
   a mesma receita do protótipo em Python (TfidfVectorizer char_wb 2-5 + RandomForestClassifier).
   Treina no navegador a partir do treino_campanhas.csv, a cada vez que a página abre.
   Funções puras, sem DOM: roda também no Node para os testes (module.exports). */
(function (raiz) {
  'use strict';

  // ---------- texto -> pedaços ----------
  // Só o que vem antes do "|" (o rótulo depois dele é livre e confunde), em minúsculas.
  function textoBase(campanha) {
    return String(campanha || '').split('|')[0].toLowerCase().replace(/\s+/g, ' ').trim();
  }
  // Igual ao analyzer "char_wb" do scikit-learn: cada palavra ganha um espaço de cada lado.
  function pedacos(texto, nMin, nMax) {
    const out = [];
    for (const p of texto.split(' ')) {
      if (!p) continue;
      const w = ' ' + p + ' ';
      for (let n = nMin; n <= nMax; n++) {
        if (w.length <= n) { out.push(w); continue; }
        for (let i = 0; i + n <= w.length; i++) out.push(w.slice(i, i + n));
      }
    }
    return out;
  }

  // ---------- TF-IDF ----------
  function ajustarTfidf(textos, nMin, nMax) {
    const vocab = new Map(), df = [];
    const docs = textos.map(t => {
      const cont = new Map();
      for (const g of pedacos(t, nMin, nMax)) {
        let i = vocab.get(g);
        if (i === undefined) { i = vocab.size; vocab.set(g, i); df.push(0); }
        cont.set(i, (cont.get(i) || 0) + 1);
      }
      for (const i of cont.keys()) df[i]++;
      return cont;
    });
    const N = textos.length;
    const idf = df.map(d => Math.log((1 + N) / (1 + d)) + 1);   // smooth_idf, como o scikit-learn
    const vet = { vocab, idf, nMin, nMax };
    return { vet, X: docs.map(c => pesar(c, idf)) };
  }
  function pesar(cont, idf) {
    const v = new Map(); let s = 0;
    for (const [i, c] of cont) { const x = c * idf[i]; v.set(i, x); s += x * x; }
    s = Math.sqrt(s) || 1;
    for (const [i, x] of v) v.set(i, x / s);
    return v;   // vetor esparso: índice -> peso (norma L2 = 1)
  }
  function transformar(vet, texto) {
    const cont = new Map();
    for (const g of pedacos(texto, vet.nMin, vet.nMax)) {
      const i = vet.vocab.get(g);
      if (i !== undefined) cont.set(i, (cont.get(i) || 0) + 1);   // pedaço desconhecido é ignorado
    }
    return pesar(cont, vet.idf);
  }

  // ---------- aleatório com semente: o mesmo treino dá sempre o mesmo modelo ----------
  function rng(semente) {
    let a = semente >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  // ---------- árvore de decisão (Gini, √p atributos por nó, cresce até as folhas ficarem puras) ----------
  function gini(cont, n) { let s = 0; for (const c of cont) s += c * c; return 1 - s / (n * n); }

  /* X: vetores esparsos (Map índice -> peso); col[f]: lista [amostra, peso] de quem tem o atributo f.
     idx: amostras do nó (com repetição, por causa do bootstrap); mult: contador reaproveitado entre os nós. */
  function arvore(X, col, y, K, idx, nSorteio, aleat, mult, estado) {
    const cont = new Array(K).fill(0);
    for (const i of idx) cont[y[i]]++;
    const n = idx.length;
    if (cont.some(c => c === n)) return { folha: cont };
    const gPai = gini(cont, n);
    let melhor = null;
    for (const i of idx) mult[i]++;
    // Como no scikit-learn: sorteia atributos do vocabulário inteiro, sem repetir, até achar √p que variem
    // dentro do nó. Os que valem 0 para todas as amostras do nó não contam (não separam nada).
    const ordem = estado.ordem;
    let validos = 0;
    for (let t = 0; t < ordem.length && validos < nSorteio; t++) {
      const k = t + Math.floor(aleat() * (ordem.length - t));
      const f = ordem[k]; ordem[k] = ordem[t]; ordem[t] = f;
      // matriz esparsa: só os valores não nulos são ordenados; os zeros ficam todos à esquerda
      const nz = [];
      for (const [i, v] of col[f]) for (let r = 0; r < mult[i]; r++) nz.push([v, y[i]]);
      if (!nz.length) continue;
      validos++;
      nz.sort((a, b) => a[0] - b[0]);
      // Gini por soma de quadrados mantida a cada passo (O(1) por corte candidato)
      const esq = cont.slice(), dir = new Array(K).fill(0);
      for (const [, c] of nz) { esq[c]--; dir[c]++; }
      let sqE = 0, sqD = 0;
      for (let c = 0; c < K; c++) { sqE += esq[c] * esq[c]; sqD += dir[c] * dir[c]; }
      let nE = n - nz.length;
      for (let p = -1; p < nz.length - 1; p++) {
        if (p >= 0) {
          const c = nz[p][1];
          sqE += 2 * esq[c] + 1; esq[c]++;
          sqD -= 2 * dir[c] - 1; dir[c]--;
          nE++;
        }
        if (nE === 0) continue;
        const atual = p >= 0 ? nz[p][0] : 0, prox = nz[p + 1][0];
        if (atual === prox) continue;
        const nD = n - nE;
        // impureza ponderada = (nE - sqE/nE + nD - sqD/nD) / n
        const g = (n - sqE / nE - sqD / nD) / n;
        if (!melhor || g < melhor.g - 1e-12) melhor = { g, f, corte: (atual + prox) / 2 };
      }
    }
    for (const i of idx) mult[i] = 0;
    if (!melhor || melhor.g >= gPai - 1e-12) return { folha: cont };
    const e = [], d = [];
    for (const i of idx) ((X[i].get(melhor.f) || 0) <= melhor.corte ? e : d).push(i);
    return {
      f: melhor.f, corte: melhor.corte,
      e: arvore(X, col, y, K, e, nSorteio, aleat, mult, estado),
      d: arvore(X, col, y, K, d, nSorteio, aleat, mult, estado),
    };
  }
  function folhaDe(no, x) {
    while (!no.folha) no = (x.get(no.f) || 0) <= no.corte ? no.e : no.d;
    return no.folha;
  }

  /* treinar(exemplos, opções)
     exemplos: [{campanha, classe}]  (classe = texto, ex. "bau")
     devolve o modelo: { prever(campanha) -> {classe, confianca, votos} , classes, nExemplos } */
  function treinar(exemplos, op) {
    op = Object.assign({ arvores: 300, semente: 0, nMin: 2, nMax: 5 }, op || {});
    // uma linha por texto de campanha: nomes repetidos não pesam mais
    const vistos = new Map();
    for (const e of exemplos) { const t = textoBase(e.campanha); if (t && e.classe) vistos.set(t, e.classe); }
    const textos = [...vistos.keys()];
    const classes = [...new Set(vistos.values())].sort();
    const y = textos.map(t => classes.indexOf(vistos.get(t)));
    const { vet, X } = ajustarTfidf(textos, op.nMin, op.nMax);
    const nAtrib = vet.idf.length, nSorteio = Math.max(1, Math.round(Math.sqrt(nAtrib)));
    const col = Array.from({ length: nAtrib }, () => []);
    X.forEach((x, i) => { for (const [j, v] of x) col[j].push([i, v]); });
    const mult = new Int32Array(X.length);
    const estado = { ordem: Array.from({ length: nAtrib }, (_, j) => j) };
    const aleat = rng(op.semente);
    const floresta = [];
    for (let a = 0; a < op.arvores; a++) {
      const idx = Array.from({ length: X.length }, () => Math.floor(aleat() * X.length));   // bootstrap
      floresta.push(arvore(X, col, y, classes.length, idx, nSorteio, aleat, mult, estado));
    }
    function prever(campanha) {
      const x = transformar(vet, textoBase(campanha));
      const prob = new Array(classes.length).fill(0);
      for (const t of floresta) {
        const f = folhaDe(t, x), s = f.reduce((a, b) => a + b, 0);
        for (let k = 0; k < f.length; k++) prob[k] += f[k] / s;
      }
      let m = 0;
      for (let k = 1; k < prob.length; k++) if (prob[k] > prob[m]) m = k;
      return { classe: classes[m], confianca: prob[m] / floresta.length };
    }
    return { prever, classes, nExemplos: textos.length, textoBase };
  }

  const API = { treinar, textoBase, pedacos };
  if (typeof module !== 'undefined' && module.exports) module.exports = API;
  else raiz.Classificador = API;
})(typeof window !== 'undefined' ? window : globalThis);
