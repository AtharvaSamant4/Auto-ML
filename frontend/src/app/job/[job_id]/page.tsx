'use client';

import { useEffect, useState, use } from 'react';
import { useRouter } from 'next/navigation';
import { motion, AnimatePresence } from 'framer-motion';
import { Activity, Database, Server, Zap, CheckCircle2, SearchCode, Brackets, Orbit } from 'lucide-react';

export default function JobStatusPage({ params }: { params: Promise<{ job_id: string }> }) {
  const router = useRouter();
  const { job_id } = use(params);
  
  const [internalPhase, setInternalPhase] = useState(0);
  const [backendStatus, setBackendStatus] = useState<string>('initializing');
  
  const phases = [
    { id: 'initializing', label: 'Allocating Memory Nodes', icon: Server },
    { id: 'data_integrity', label: 'Verifying Matrix Mapping', icon: Brackets },
    { id: 'pipeline_engineering', label: 'NSGA-II Topology Search', icon: Orbit },
    { id: 'hyperparameter_search', label: 'Optimizing SLSQP Weights', icon: Activity },
    { id: 'completed', label: 'Ensemble Exported', icon: CheckCircle2 }
  ];

  useEffect(() => {
    const interval = setInterval(async () => {
      try {
        const res = await fetch(`http://localhost:8000/api/job/${job_id}`);
        const data = await res.json();
        
        setBackendStatus(data.status);

        if (data.status === 'completed' || data.status === 'failed') {
          setInternalPhase(4);
          clearInterval(interval);
        }
      } catch (err) {
         console.error(err);
      }
    }, 2000);
    return () => clearInterval(interval);
  }, [job_id]);

  useEffect(() => {
    if (backendStatus === 'completed' || backendStatus === 'failed') return;
    const timer = setInterval(() => {
      setInternalPhase(prev => (prev < 3 ? prev + 1 : prev));
    }, 5500); // 5.5s fake sequential pacing simulation
    return () => clearInterval(timer);
  }, [backendStatus]);

  const progressPercent = ((internalPhase + 1) / phases.length) * 100;

  return (
    <div className="min-h-screen flex items-center justify-center -mt-16 px-4">
      <div className="absolute top-[20%] left-[30%] w-96 h-96 bg-indigo-900/40 rounded-full blur-[120px] pointer-events-none" />
      <div className="absolute top-[50%] right-[30%] w-96 h-96 bg-pink-900/30 rounded-full blur-[120px] pointer-events-none" />
      
      <motion.div 
        initial={{ opacity: 0, y: 30, scale: 0.95 }}
        animate={{ opacity: 1, y: 0, scale: 1 }}
        transition={{ duration: 0.8, ease: "easeOut" }}
        className="glass-panel w-full max-w-2xl p-10 rounded-3xl border border-white/10 shadow-[0_0_80px_-15px_rgba(99,102,241,0.2)] relative overflow-hidden bg-black/50 backdrop-blur-3xl"
      >
        <div className="absolute inset-x-0 top-0 h-1.5 bg-slate-900 overflow-hidden">
           <motion.div 
              className="h-full bg-gradient-to-r from-purple-500 via-pink-500 to-indigo-500 relative"
              initial={{ width: '0%' }}
              animate={{ width: `${progressPercent}%` }}
              transition={{ duration: 1.5, ease: 'circOut' }}
           >
              <div className="absolute inset-x-0 top-0 h-full bg-white/20 animate-pulse"></div>
           </motion.div>
        </div>
        
        <div className="flex flex-col items-center justify-center space-y-10 max-w-lg mx-auto py-8">
           
           <div className="relative">
              <motion.div 
                 animate={{ rotate: 360 }}
                 transition={{ repeat: Infinity, duration: 4, ease: "linear" }}
                 className="absolute -inset-6 border border-dashed border-indigo-500/30 rounded-full"
              />
               <motion.div 
                 animate={{ rotate: -360 }}
                 transition={{ repeat: Infinity, duration: 8, ease: "linear" }}
                 className="absolute -inset-10 border border-purple-500/10 rounded-full"
              />
              <div className="w-24 h-24 bg-black border border-white/10 rounded-full flex items-center justify-center shadow-[0_0_30px_0_rgba(99,102,241,0.2)] relative z-10">
                 {backendStatus === 'completed' ? (
                     <motion.div initial={{ scale: 0 }} animate={{ scale: 1 }}><CheckCircle2 className="w-12 h-12 text-emerald-400 drop-shadow-[0_0_10px_rgba(52,211,153,0.8)]" /></motion.div>
                 ) : backendStatus === 'failed' ? (
                     <Activity className="w-12 h-12 text-rose-500" />
                 ) : (
                     <Zap className="w-12 h-12 text-indigo-400 drop-shadow-[0_0_10px_rgba(129,140,248,0.8)] animate-pulse" />
                 )}
              </div>
           </div>
           
           <div className="text-center space-y-3">
             <h2 className="text-3xl font-black text-transparent bg-clip-text bg-gradient-to-br from-white to-slate-400 tracking-tight">
                {backendStatus === 'completed' ? 'Extraction Complete' : 'Compiling Matrix'}
             </h2>
             <p className="text-slate-400 font-medium tracking-wide">Job UUID: <span className="text-slate-300 font-mono text-sm ml-1 p-1 bg-white/5 rounded-md border border-white/10">{job_id.substring(0,8)}</span></p>
           </div>
           
           <div className="w-full space-y-4 pt-6">
             {phases.slice(1, -1).map((phase, i) => {
                const actualIdx = i + 1;
                const isActive = actualIdx <= internalPhase;
                const isCurrent = actualIdx === internalPhase && backendStatus !== 'completed';
                const Icon = phase.icon;
                
                return (
                  <motion.div 
                    key={phase.id} 
                    initial={{ x: -20, opacity: 0 }}
                    animate={{ x: 0, opacity: 1 }}
                    transition={{ delay: actualIdx * 0.1 }}
                    className={`relative flex items-center p-4 rounded-xl transition-all duration-500 ${isActive ? 'bg-indigo-500/[0.03] border-indigo-500/20' : 'bg-black/40 border-slate-900'} border`}
                  >
                     {/* Connecting structural line */}
                     {i !== phases.length - 3 && (
                        <div className={`absolute top-14 left-7 w-[2px] h-6 overflow-hidden bg-slate-900`}>
                           {isActive && <motion.div layoutId={`line-${i}`} initial={{ height: 0 }} animate={{ height: '100%' }} className="bg-indigo-500 w-full" transition={{ duration: 0.5 }}/>}
                        </div>
                     )}
                     
                     <div className={`flex flex-col items-center justify-center w-6 h-6 rounded-full border mr-4 z-10 transition-colors duration-700 ${isActive ? (isCurrent ? 'border-purple-400 bg-purple-500/10 text-purple-400 shadow-[0_0_10px_rgba(168,85,247,0.4)]' : 'border-emerald-500 bg-emerald-500/10 text-emerald-400') : 'border-slate-800 bg-black'}`}>
                        {isActive && !isCurrent ? <CheckCircle2 className="w-3.5 h-3.5" /> : <div className={`w-2 h-2 rounded-full ${isActive ? 'bg-purple-400 animate-ping' : 'bg-slate-800'}`} />}
                     </div>
                     
                     <div className="flex items-center gap-3">
                        <Icon className={`w-4 h-4 transition-colors ${isActive ? 'text-indigo-400' : 'text-slate-700'}`} />
                        <span className={`text-[15px] font-bold tracking-wide transition-colors ${isActive ? 'text-white drop-shadow-md' : 'text-slate-600'}`}>{phase.label}</span>
                     </div>
                     
                     <AnimatePresence>
                         {isCurrent && (
                            <motion.span 
                               initial={{ opacity: 0, x: -5 }} animate={{ opacity: 1, x: 0 }} exit={{ opacity: 0, x: 5 }}
                               className="ml-auto text-[11px] font-black tracking-widest uppercase text-indigo-400/80 animate-pulse border border-indigo-500/30 px-2 py-1 rounded-md bg-indigo-500/10"
                            >
                               Executing Tasks
                            </motion.span>
                         )}
                     </AnimatePresence>
                  </motion.div>
                )
             })}
           </div>

           <AnimatePresence>
             {backendStatus === 'completed' && (
               <motion.div 
                 initial={{ opacity: 0, y: 10, filter: 'blur(10px)' }}
                 animate={{ opacity: 1, y: 0, filter: 'blur(0px)' }}
                 transition={{ delay: 0.5, type: 'spring' }}
                 className="w-full pt-8"
               >
                 <button
                   onClick={() => router.push(`/results/${job_id}`)}
                   className="relative group w-full flex items-center justify-center gap-2 py-5 bg-white text-black font-black tracking-wide rounded-2xl transition-all hover:scale-[1.02] active:scale-[0.98] shadow-[0_0_30px_-5px_rgba(255,255,255,0.4)]"
                 >
                   Mount Evaluation Array
                   <SearchCode className="w-5 h-5 ml-2 group-hover:translate-x-1 transition-transform" />
                   <div className="absolute inset-0 rounded-2xl bg-white blur opacity-20 group-hover:opacity-40 transition-opacity"></div>
                 </button>
               </motion.div>
             )}
           </AnimatePresence>
           
        </div>
      </motion.div>
    </div>
  );
}
