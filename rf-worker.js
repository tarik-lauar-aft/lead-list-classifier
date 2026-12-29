/* Treina e roda o random forest fora da thread da página, para a tela não travar durante o treino. */
importScripts('classifier.js');
let modelo = null;
self.onmessage = function (e) {
  const m = e.data;
  try {
    if (m.tipo === 'treinar') {
      const t0 = Date.now();
      modelo = self.Classificador.treinar(m.exemplos, m.opcoes);
      self.postMessage({ tipo: 'pronto', nExemplos: modelo.nExemplos, classes: modelo.classes, ms: Date.now() - t0 });
    } else if (m.tipo === 'prever') {
      self.postMessage({ tipo: 'previsoes', resultados: m.campanhas.map(c => [c, modelo.prever(c)]) });
    }
  } catch (err) {
    self.postMessage({ tipo: 'erro', msg: (err && err.message) || String(err) });
  }
};
