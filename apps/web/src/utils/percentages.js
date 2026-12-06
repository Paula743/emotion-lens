// Convierte puntajes crudos en porcentajes enteros que suman exactamente 100.
// Una emoción sin dato queda en 0. Si ninguna tiene dato, todas quedan en 0.
export function normalizar(puntajes, ids) {
  const valores = ids.map((id) => {
    const n = Number(puntajes?.[id])
    return Number.isFinite(n) && n > 0 ? n : 0
  })
  const total = valores.reduce((a, b) => a + b, 0)
  if (total === 0) return Object.fromEntries(ids.map((id) => [id, 0]))

  const exactos = valores.map((v) => (v * 100) / total)
  const enteros = exactos.map(Math.floor)
  const faltan = 100 - enteros.reduce((a, b) => a + b, 0)

  // Método del residuo mayor: los puntos sobrantes van a las fracciones más grandes.
  exactos
    .map((v, i) => ({ i, resto: v - enteros[i] }))
    .sort((a, b) => b.resto - a.resto)
    .slice(0, faltan)
    .forEach(({ i }) => enteros[i]++)

  return Object.fromEntries(ids.map((id, i) => [id, enteros[i]]))
}

export function emocionPredominante(porcentajes, emociones) {
  let mejor = null
  for (const e of emociones) {
    const valor = porcentajes[e.id] ?? 0
    if (valor > 0 && (!mejor || valor > porcentajes[mejor.id])) mejor = e
  }
  return mejor
}
