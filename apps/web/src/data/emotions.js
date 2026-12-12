/**
 * Catálogo de emociones mostradas en la interfaz.
 * Cada `id` coincide con las claves que devuelve la API en `scores`
 * (definidas en MAPEO_FRONT dentro de apps/api/app/main.py).
 */
import furia from '../assets/images/anger.png'
import ansiedad from '../assets/images/anxiety.png'
import alegria from '../assets/images/joy.png'
import desagrado from '../assets/images/disgust.png'
import tristeza from '../assets/images/sadness.png'
import temor from '../assets/images/fear.png'
import sorpresa from '../assets/images/surprise.png'

export const EMOCIONES = [
  { id: 'furia', nombre: 'Furia', color: '#FE7157', imagen: furia },
  { id: 'ansiedad', nombre: 'Neutral', color: '#FEA53A', imagen: ansiedad },
  { id: 'alegria', nombre: 'Alegría', color: '#FEE562', imagen: alegria },
  { id: 'desagrado', nombre: 'Desagrado', color: '#8CF99F', imagen: desagrado },
  { id: 'tristeza', nombre: 'Tristeza', color: '#5BDAFB', imagen: tristeza },
  { id: 'temor', nombre: 'Temor', color: '#DAAAFE', imagen: temor },
  { id: 'sorpresa', nombre: 'Sorpresa', color: '#45E6A8', imagen: sorpresa },
]