export default function CausalDiagramPage() {
  return (
    <div className="h-full flex flex-col p-6 space-y-4">
      <header>
        <h1 className="text-3xl font-bold tracking-tight">Causal Diagram</h1>
        <p className="text-gray-500 dark:text-gray-400 mt-2">
          Interactive causal impact graph illustrating the relationships between various risk factors and adolescent suicide.
        </p>
      </header>
      
      <div className="flex-1 bg-white dark:bg-zinc-900 border border-gray-200 dark:border-zinc-800 rounded-2xl overflow-hidden shadow-sm">
        <iframe 
          src="/causal_graph.html" 
          className="w-full h-full border-0"
          title="Causal Diagram"
        />
      </div>
    </div>
  );
}
