import type { Metadata } from 'next';
import './globals.css';
import { Inter } from 'next/font/google';

const inter = Inter({ subsets: ['latin'] });

export const metadata: Metadata = {
  title: 'Cortex ML - Enterprise AutoML',
  description: 'Production-Grade ML Models in Seconds',
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" className="dark" suppressHydrationWarning>
      <body className={`${inter.className} bg-[#000000] min-h-screen text-slate-100 flex flex-col antialiased selection:bg-purple-500/30 selection:text-purple-200`} suppressHydrationWarning>
        {/* Deep Space Background / Effects */}
        <div className="fixed inset-0 -z-10 bg-[radial-gradient(ellipse_at_top,_var(--tw-gradient-stops))] from-indigo-900/20 via-[#000000] to-[#000000]"></div>
        <div className="fixed inset-0 -z-10 bg-[linear-gradient(to_right,#80808012_1px,transparent_1px),linear-gradient(to_bottom,#80808012_1px,transparent_1px)] bg-[size:24px_24px]"></div>
        
        {/* Premium Navigation Header */}
        <nav className="fixed top-0 w-full z-50 border-b border-white/[0.05] bg-black/40 backdrop-blur-xl">
          <div className="max-w-7xl mx-auto px-6 h-16 flex items-center justify-between backdrop-saturate-150">
            <div className="flex items-center space-x-3 cursor-pointer">
              <div className="w-8 h-8 rounded-[10px] bg-gradient-to-br from-indigo-500 via-purple-500 to-pink-500 flex items-center justify-center p-[1px]">
                 <div className="w-full h-full bg-black/80 rounded-[9px] flex items-center justify-center">
                    <span className="font-black text-transparent bg-clip-text bg-gradient-to-br from-indigo-200 to-white text-[10px] tracking-widest">CX</span>
                 </div>
              </div>
              <span className="text-[17px] font-semibold tracking-tight text-white/90">Cortex<span className="text-white/40 font-normal">.ml</span></span>
            </div>
            
            <div className="hidden md:flex items-center space-x-8 text-[13px] font-medium text-white/50">
              <a href="/" className="hover:text-white transition-colors duration-300">Workspace</a>
              <a href="#" className="hover:text-white transition-colors duration-300">Pipelines</a>
              <a href="#" className="hover:text-white transition-colors duration-300">Registry</a>
              <div className="h-4 w-[1px] bg-white/10"></div>
              <a href="#" className="flex items-center space-x-2 text-white/80 hover:text-white transition-colors">
                <div className="w-6 h-6 rounded-full bg-gradient-to-r from-emerald-400 to-cyan-400 p-[1px]">
                   <img src="https://api.dicebear.com/7.x/avataaars/svg?seed=Felix" alt="Avatar" className="w-full h-full rounded-full bg-black" />
                </div>
              </a>
            </div>
          </div>
        </nav>
        
        {/* Main Injection Portal */}
        <main className="flex-1 pt-16 relative w-full h-full">
          {children}
        </main>
      </body>
    </html>
  );
}
