export default function DataPreprocessingPage() {
  return (
    <div className="h-full flex flex-col p-6 space-y-4">
      <header>
        <h1 className="text-3xl font-bold tracking-tight">Data Preprocessing</h1>
        <p className="text-gray-500 dark:text-gray-400 mt-2">
          Sankey visual map tracking how missing labels and edge cases were imputed to balance the dataset.
        </p>
      </header>
      
      <div className="flex-1 bg-white dark:bg-zinc-900 border border-gray-200 dark:border-zinc-800 rounded-2xl overflow-hidden shadow-sm">
        <iframe 
          src="/sankey_chart.html" 
          className="w-full h-full border-0"
          title="Data Preprocessing Sankey Diagram"
        />
      </div>
    </div>
  );
}
