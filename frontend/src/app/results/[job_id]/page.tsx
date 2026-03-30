'use client';

import { useEffect, useState } from 'react';
import { useRouter } from 'next/navigation';
import { motion, AnimatePresence } from 'framer-motion';
import { Trophy, ChevronRight, Activity, Cpu, Box, Sparkles, Network } from 'lucide-react';
import { use } from 'react';

export default function ResultsPage({ params }: { params: Promise<{ job_id: string }> }) {
  const router = useRouter();
  const { job_id } = use(params);
  
  const [data, setData] = useState<any>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetch(`http://localhost:8000/api/job/${job_id}`)
      .then(res => res.json())
      .then(d => { setData(d); setLoading(false); })
      .catch(e => { console.error(e); setLoading(false); });
  }, [job_id]);

  if (loading) {
    return (
       <div className="min-h-screen flex items-center justify-center p-8">
         <div className="animate-pulse flex items-center gap-3">
            <Cpu className="w-6 h-6 text-purple-500" />
            <span className="text-slate-400 font-medium">Extracting Architecture Topology...</span>
         </div>
       </div>
    );
  }

  if (!data?.leaderboard) return <div className="p-8 text-rose-500">Evaluation data stream missing.</div>;

  const bestModel = data.leaderboard[0];

  return (
    <div className="min-h-screen pt-8 px-4 overflow-x-hidden relative">
      <div className="absolute top-[5%] right-[20%] w-[500px] h-[500px] bg-purple-600/20 rounded-full blur-[160px] pointer-events-none" />
      <div className="absolute top-[40%] left-[10%] w-[400px] h-[400px] bg-indigo-600/10 rounded-full blur-[140px] pointer-events-none" />
      
      <div className="max-w-7xl mx-auto space-y-12 pb-32">
        <motion.div 
           initial={{ opacity: 0, y: 10 }}
           animate={{ opacity: 1, y: 0 }}
           className="flex items-center justify-between"
        >
          <div>
            <h1 className="text-4xl font-extrabold tracking-tight text-white mb-2">Evaluation Matrices</h1>
            <p className="text-slate-400 text-sm font-medium">Job Record: <span className="font-mono text-purple-400">{job_id}</span></p>
          </div>
          <button 
             onClick={() => router.push(`/predict?model_id=${data.model_id || `${job_id}_ensemble_model`}`)}
             className="px-6 py-3 rounded-full bg-white text-black font-semibold tracking-wide flex items-center gap-2 hover:bg-slate-200 transition-colors shadow-lg shadow-white/10"
          >
             Deploy Predictor <ChevronRight className="w-4 h-4" />
          </button>
        </motion.div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
           
           {/* Global Best Model Architecture Card */}
           <motion.div 
             initial={{ opacity: 0, scale: 0.95 }}
             animate={{ opacity: 1, scale: 1 }}
             transition={{ duration: 0.5, delay: 0.1 }}
             className="lg:col-span-1 glass-panel rounded-3xl p-8 relative overflow-hidden group shadow-[0_0_60px_-15px_rgba(168,85,247,0.3)] bg-gradient-to-b from-[#101018] to-black border border-purple-500/20"
           >
              <div className="absolute -inset-1 bg-gradient-to-b from-purple-500/10 to-transparent blur-md pointer-events-none" />
              
              <div className="relative z-10 flex flex-col h-full space-y-8">
                 <div className="inline-flex items-center space-x-2 px-3 py-1 rounded-full bg-slate-900 border border-slate-800 text-[11px] font-bold text-slate-300 w-fit">
                    <Trophy className="w-3.5 h-3.5 text-yellow-400" />
                    <span>CHAMPION ARCHITECTURE</span>
                 </div>
                 
                 <div>
                    <h2 className="text-4xl font-black text-transparent bg-clip-text bg-gradient-to-br from-white to-slate-400 tracking-tight leading-10 break-words line-clamp-3">
                      {bestModel.name}
                    </h2>
                    {bestModel.weights && bestModel.weights.length > 0 && (
                        <p className="mt-3 text-xs font-mono text-indigo-300 bg-indigo-500/10 border border-indigo-500/20 px-2 py-1 rounded w-fit">
                          W = [{bestModel.weights.map((w: number) => w.toFixed(2)).join(', ')}]
                        </p>
                    )}
                 </div>
                 
                 <div className="space-y-4 pt-4 border-t border-white/5 flex-1">
                    <div className="flex justify-between items-end">
                       <span className="text-sm font-medium text-slate-500 flex items-center gap-2"><Activity className="w-4 h-4"/> Primary Metric</span>
                       <span className="text-3xl font-black text-white">{Number(bestModel.raw_metric).toFixed(4)}</span>
                    </div>
                    <div className="flex justify-between items-end">
                       <span className="text-sm font-medium text-slate-500 flex items-center gap-2"><Cpu className="w-4 h-4"/> Inf Latency</span>
                       <span className="text-lg font-bold text-slate-300">{Number(bestModel.latency).toFixed(5)}s</span>
                    </div>
                    <div className="flex justify-between items-end">
                       <span className="text-sm font-medium text-slate-500 flex items-center gap-2"><Box className="w-4 h-4"/> Memory Size</span>
                       <span className="text-lg font-bold text-slate-300">{Number(bestModel.size_mb).toFixed(2)} MB</span>
                    </div>
                 </div>
              </div>
           </motion.div>

           {/* Full Pareton/SLSQP Evaluation Table */}
           <motion.div 
             initial={{ opacity: 0, x: 20 }}
             animate={{ opacity: 1, x: 0 }}
             transition={{ duration: 0.5, delay: 0.2 }}
             className="lg:col-span-2 glass-panel rounded-3xl overflow-hidden border border-white/5 bg-black/40 backdrop-blur-3xl shadow-2xl"
           >
              <div className="w-full overflow-x-auto">
                 <table className="w-full text-left border-collapse min-w-[700px]">
                    <thead>
                      <tr className="border-b border-white/10 text-[10px] font-black tracking-widest text-slate-500 uppercase bg-white/[0.02]">
                        <th className="px-8 py-5">Rank</th>
                        <th className="px-8 py-5">Topology Engine</th>
                        <th className="px-8 py-5 text-right">Inf Speed</th>
                        <th className="px-8 py-5 text-right">Payload</th>
                        <th className="px-8 py-5 text-right">Metric</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-white/5">
                      {data.leaderboard.map((item: any, i: number) => (
                        <tr 
                          key={i} 
                          className={`group transition-all duration-300 hover:bg-white/[0.02] ${i === 0 ? 'bg-indigo-500/5 relative' : 'bg-transparent'}`}
                        >
                          {i === 0 && <div className="absolute inset-y-0 left-0 w-[2px] bg-indigo-500 rounded-r-md"></div>}
                          
                          <td className="px-8 py-6 align-top">
                            {i === 0 ? 
                              <span className="inline-flex items-center justify-center w-6 h-6 rounded-full bg-gradient-to-br from-indigo-500 to-purple-500 text-[10px] font-black text-white shadow-[0_0_15px_-3px_rgba(99,102,241,0.5)]">1</span> : 
                              <span className="text-slate-500 font-bold text-sm">#{i + 1}</span>
                            }
                          </td>
                          <td className="px-8 py-6">
                             <div className="flex flex-col gap-2">
                               <p className="font-bold text-slate-200 text-[15px] leading-tight max-w-[280px] break-words">
                                  {item.name}
                                  {i === 0 && <Sparkles className="inline-block w-4 h-4 ml-2 text-indigo-400 -translate-y-0.5" />}
                               </p>
                               {item.is_pareto && (
                                   <div className="flex items-center gap-1.5 w-fit">
                                      <Network className="w-3 h-3 text-emerald-400" />
                                      <span className="text-[9px] font-black uppercase tracking-widest text-emerald-400/80">Pareto Optima</span>
                                   </div>
                               )}
                             </div>
                          </td>
                          <td className="px-8 py-6 font-mono text-right text-slate-400 text-sm align-top">{item.latency ? Number(item.latency).toFixed(4) + "s" : "-"}</td>
                          <td className="px-8 py-6 font-mono text-right text-slate-400 text-sm align-top">{item.size_mb ? Number(item.size_mb).toFixed(2) + "MB" : "-"}</td>
                          <td className={`px-8 py-6 font-mono text-right text-sm align-top ${i===0 ? 'text-white font-black text-base' : 'text-slate-400 font-bold'}`}>{Number(item.raw_metric).toFixed(4)}</td>
                        </tr>
                      ))}
                    </tbody>
                 </table>
              </div>
           </motion.div>

        </div>
      </div>
    </div>
  );
}
