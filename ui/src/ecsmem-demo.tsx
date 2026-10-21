import React from 'react';
import { createRoot } from 'react-dom/client';
import ECSMemPanel from './components/memory/ECSMemPanel';
createRoot(document.getElementById('root')!).render(<React.StrictMode><ECSMemPanel projectPath="/ecsmem-demo"/></React.StrictMode>);
