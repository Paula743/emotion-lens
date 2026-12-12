/**
 * Utilidades para normalizar puntajes de emociones y determinar la predominante.
 */

/**
 * Convierte puntajes crudos en porcentajes enteros que suman exactamente 100.
 * Una emoción sin dato queda en 0; si ninguna tiene dato, todas quedan en 0.
 *
 * @param {Record<string, number>} puntajes - Mapa de puntajes devuelto por la API.
 * @param {string[]} ids - Lista ordenada de identificadores de emoción.
 * @returns {Record<string, number>} Porcentajes enteros por identificador.
 */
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

/**
 * Devuelve la emoción con el porcentaje más alto (mayor a 0), o null si no hay datos.
 *
 * @param {Record<string, number>} porcentajes - Porcentajes normalizados por emoción.
 * @param {Array<{id: string, nombre: string}>} emociones - Catálogo de emociones.
 */
export function emocionPredominante(porcentajes, emociones) {
  let mejor = null
  for (const e of emociones) {
    const valor = porcentajes[e.id] ?? 0
    if (valor > 0 && (!mejor || valor > porcentajes[mejor.id])) mejor = e
  }
  return mejor
}
