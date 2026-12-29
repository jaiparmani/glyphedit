import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { App } from './App'
import { applyTheme } from './state/theme'
import { EngineStatus } from './components/EngineStatus'
import { store } from './state/store'
import { startThreads } from './threads'
import './styles.css'
import './objects.css'

applyTheme()
void startThreads(() => !store.get().doc && !store.get().busy)
createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
    <EngineStatus />
  </StrictMode>,
)
