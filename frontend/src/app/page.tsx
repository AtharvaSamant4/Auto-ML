'use client';

import { useState } from 'react';
import { useRouter } from 'next/navigation';
import { motion, AnimatePresence } from 'framer-motion';
import { UploadCloud, Zap, Database, ArrowRight, Layers, FileCode2, Cpu, Sparkles } from 'lucide-react';

export default function Home() {
  const router = useRouter();
  const [file, setFile] = useState<File | null>(null);
  const [columns, setColumns] = useState<string[]>([]);
  const [targetColumn, setTargetColumn] = useState('');
  const [predictedTaskType, setPredictedTaskType] = useState<string>('');
  const [isLoading, setIsLoading] = useState(false);
  const [datasetId, setDatasetId] = useState('');
  const [isDragging, setIsDragging] = useState(false);

  // Simplified Drop/Upload Handlers
  const handleDragOver = (e: React.DragEvent) => { e.preventDefault(); setIsDragging(true); };
  const handleDragLeave = (e: React.DragEvent) => { e.preventDefault(); setIsDragging(false); };
  const handleDrop = async (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
       await handleFileUpload(e.dataTransfer.files[0]);
    }
  };
  const handleFileInput = async (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      await handleFileUpload(e.target.files[0]);
    }
  };

  const handleFileUpload = async (selectedFile: File) => {
    setFile(selectedFile);
    setIsLoading(true);
    const formData = new FormData();
    formData.append('file', selectedFile);

    try {
      const res = await fetch('http://localhost:8000/api/upload', {
        method: 'POST',
        body: formData,
      });
      const data = await res.json();
      setDatasetId(data.dataset_id);
      setColumns(data.columns);
      
      const targetHint = data.columns[data.columns.length - 1];
      setTargetColumn(targetHint);
      
      let targetType = 'numeric';
      if (data.column_stats) {
          const stats = data.column_stats.find((c: any) => c.name === targetHint);
          if (stats) targetType = stats.type;
      }
      
      setPredictedTaskType(targetType === 'categorical' ? 'Classification' : 'Regression');
    } catch (error) {
      console.error('Upload failed', error);
      alert('Upload failed. Please check backend connection.');
    } finally {
      setIsLoading(false);
    }
  };

  const startTraining = async () => {
    if (!datasetId || !targetColumn) return;
    setIsLoading(true);
    try {
      const res = await fetch('http://localhost:8000/api/train', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          dataset_id: datasetId,
          target_column: targetColumn,
          n_trials: 15
        }),
      });
      const data = await res.json();
      router.push(`/job/${data.job_id}`);
    } catch (error) {
      console.error('Training failed', error);
      alert('Failed to start training.');
      setIsLoading(false);
    }
  };

  return (
    <div className="min-h-screen relative overflow-hidden flex flex-col items-center justify-start pt-20 pb-32">
      
      {/* Background Orbs */}
      <div className="absolute top-[10%] left-[20%] w-96 h-96 bg-purple-600/20 rounded-full blur-[120px] pointer-events-none" />
      <div className="absolute top-[30%] right-[10%] w-[500px] h-[500px] bg-indigo-600/10 rounded-full blur-[140px] pointer-events-none" />

      <div className="max-w-6xl w-full px-6 flex flex-col lg:flex-row items-center gap-16 z-10 mt-12">
        {/* Left Side: Hero Text */}
        <motion.div 
           initial={{ opacity: 0, x: -30 }}
           animate={{ opacity: 1, x: 0 }}
           transition={{ duration: 0.8, ease: "easeOut" }}
           className="flex-1 space-y-8"
        >
          <div className="inline-flex items-center space-x-2 px-3 py-1 rounded-full bg-slate-900 border border-slate-800 text-xs font-medium text-slate-300">
            <Sparkles className="w-4 h-4 text-purple-400" />
            <span>AutoML Engine 2.0 is now live</span>
          </div>
          
          <h1 className="text-5xl lg:text-7xl font-extrabold tracking-tight leading-[1.1] text-white">
            Production ML <br/>
            <span className="text-transparent bg-clip-text bg-gradient-to-r from-indigo-400 via-purple-400 to-pink-400">
               Built in Seconds.
            </span>
          </h1>
          
          <p className="text-lg text-slate-400 max-w-xl leading-relaxed">
            Automated feature engineering, deep pareto optimization boundaries, and native OOF stacking. Drop your dataset in and let Cortex natively extract multi-objective optimal architectures securely into memory.
          </p>
          
          <div className="flex items-center gap-6 text-sm text-slate-400 font-medium">
             <div className="flex items-center gap-2">
                 <Cpu className="w-5 h-5 text-indigo-500" /> NSGA-II Fronts
             </div>
             <div className="flex items-center gap-2">
                 <Layers className="w-5 h-5 text-purple-500" /> Caruana Ensembles
             </div>
             <div className="flex items-center gap-2">
                 <Zap className="w-5 h-5 text-pink-500" /> SLSQP Optimization
             </div>
          </div>
        </motion.div>

        {/* Right Side: Glassmorphic Interactive Console */}
        <motion.div 
           initial={{ opacity: 0, y: 30 }}
           animate={{ opacity: 1, y: 0 }}
           transition={{ duration: 0.8, delay: 0.2, ease: "easeOut" }}
           className="flex-1 w-full max-w-md relative"
        >
           {/* Card Background Glow */}
           <div className="absolute -inset-1 bg-gradient-to-r from-purple-600 to-indigo-600 rounded-2xl blur-lg opacity-20 group-hover:opacity-40 transition duration-1000 group-hover:duration-200"></div>
           
           <div className="glass-panel rounded-2xl p-8 relative overflow-hidden backdrop-blur-2xl border border-white/10 shadow-2xl bg-black/50">
             
             {!file ? (
                <div 
                  className={`border-2 border-dashed rounded-xl p-10 flex flex-col items-center justify-center text-center transition-all duration-300 ${isDragging ? 'border-purple-500 bg-purple-500/10' : 'border-slate-800 hover:border-slate-600 hover:bg-slate-900/50'}`}
                  onDragOver={handleDragOver}
                  onDragLeave={handleDragLeave}
                  onDrop={handleDrop}
                >
                  <input type="file" id="file" className="hidden" accept=".csv" onChange={handleFileInput} />
                  <label htmlFor="file" className="cursor-pointer flex flex-col items-center">
                     <div className="w-16 h-16 rounded-full bg-slate-900 border border-slate-800 flex items-center justify-center mb-6 text-slate-400 shadow-inner group transition-transform hover:scale-110">
                        {isLoading ? <Zap className="w-8 h-8 animate-pulse text-indigo-400" /> : <UploadCloud className="w-8 h-8 group-hover:text-purple-400 transition-colors" />}
                     </div>
                     <span className="text-lg font-semibold text-white mb-2">{isLoading ? 'Processing Pipeline...' : 'Drag & Drop Dataset'}</span>
                     <span className="text-xs text-slate-500">Supports CSV, Parquet up to 5GB</span>
                  </label>
                </div>
             ) : (
                <AnimatePresence>
                  <motion.div 
                    initial={{ opacity: 0, scale: 0.95 }}
                    animate={{ opacity: 1, scale: 1 }}
                    className="space-y-6"
                  >
                     <div className="flex items-center gap-4 p-4 rounded-xl bg-slate-900/80 border border-slate-800">
                       <div className="p-3 rounded-lg bg-indigo-500/20 text-indigo-400">
                          <Database className="w-6 h-6" />
                       </div>
                       <div className="flex-1 overflow-hidden">
                          <p className="text-sm font-semibold text-white truncate">{file.name}</p>
                          <p className="text-xs text-slate-400">{(file.size / 1024 / 1024).toFixed(2)} MB • {columns.length} Features extracted</p>
                       </div>
                     </div>

                     <div className="space-y-2">
                       <label className="text-xs font-semibold text-slate-400 uppercase tracking-wider">Predictive Target Engine</label>
                       <div className="relative">
                         <select 
                           value={targetColumn}
                           onChange={(e) => setTargetColumn(e.target.value)}
                           className="w-full bg-slate-900 border border-slate-800 text-white text-sm rounded-lg p-3 appearance-none focus:ring-2 focus:ring-purple-500 focus:border-transparent transition-all outline-none"
                         >
                           {columns.map(c => <option key={c} value={c}>{c}</option>)}
                         </select>
                         <div className="absolute inset-y-0 right-0 flex items-center pr-3 pointer-events-none text-slate-500">
                            <ArrowRight className="w-4 h-4 transform rotate-90" />
                         </div>
                       </div>
                       {predictedTaskType && (
                         <p className="text-xs text-indigo-400 font-medium flex items-center gap-1 mt-2">
                           <Zap className="w-3 h-3" /> Auto-detected Sequence: <span className="text-white">{predictedTaskType}</span>
                         </p>
                       )}
                     </div>

                     <div className="pt-4">
                       <button
                         onClick={startTraining}
                         disabled={isLoading}
                         className="relative group w-full flex items-center justify-center gap-2 py-3.5 px-4 bg-white text-black font-semibold rounded-xl transition-all hover:scale-[1.02] active:scale-[0.98] disabled:opacity-50 disabled:hover:scale-100"
                       >
                         {isLoading ? (
                            <>
                              <svg className="animate-spin -ml-1 mr-3 h-5 w-5 text-black" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24"><circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle><path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path></svg>
                              Allocating Memory...
                            </>
                         ) : (
                            <>
                              Compile Neural Stack <ArrowRight className="w-4 h-4 ml-1 group-hover:translate-x-1 transition-transform" />
                            </>
                         )}
                         <div className="absolute inset-0 rounded-xl bg-white blur opacity-20 group-hover:opacity-40 transition-opacity"></div>
                       </button>
                     </div>
                  </motion.div>
                </AnimatePresence>
             )}
           </div>
        </motion.div>
      </div>
      
      {/* Decorative Bottom Fade */}
      <div className="absolute bottom-0 left-0 right-0 h-32 bg-gradient-to-t from-black to-transparent pointer-events-none"></div>
    </div>
  );
}
