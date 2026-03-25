export default function AcademicPaperPage() {
  return (
    <div className="h-full flex flex-col p-6 space-y-4">
      <header>
        <h1 className="text-3xl font-bold tracking-tight">Academic Paper</h1>
        <p className="text-gray-500 dark:text-gray-400 mt-2">
          AI4Hope: Causal Discovery and Risk Prediction in Youth Suicide Prevention
        </p>
      </header>
      
      <div className="flex-1 bg-white dark:bg-zinc-900 border border-gray-200 dark:border-zinc-800 rounded-2xl overflow-hidden shadow-sm">
        <iframe 
          src="/AI4Hope_Project.pdf" 
          className="w-full h-full border-0"
          title="Academic Paper"
        />
      </div>
    </div>
  );
}
