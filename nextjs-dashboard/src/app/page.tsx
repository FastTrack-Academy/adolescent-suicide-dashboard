export default function Home() {
  return (
    <div className="p-10 max-w-5xl mx-auto space-y-12">
      <header className="space-y-4">
        <h1 className="text-4xl md:text-5xl font-extrabold tracking-tight">
          AI4Hope
        </h1>
        <p className="text-xl text-gray-500 dark:text-gray-400 max-w-3xl leading-relaxed">
          Causal Discovery and Risk Prediction in Youth Suicide Prevention
        </p>
      </header>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
        <div className="bg-white dark:bg-zinc-900 border border-gray-200 dark:border-zinc-800 p-8 rounded-2xl shadow-sm hover:shadow-md transition-shadow">
          <h2 className="text-2xl font-bold mb-4 flex items-center gap-2">
            <span>🌟</span> Project Overview
          </h2>
          <p className="text-gray-600 dark:text-gray-300 mb-4 leading-relaxed">
            Finalist in the Big Data Competition 2024, under the theme &quot;Harnessing AI &amp; Open Data to Combat Social Inequities Among Adolescents.&quot;
          </p>
          <p className="text-gray-600 dark:text-gray-300 mb-4 leading-relaxed">
            This project leverages <strong>open data analytics and machine learning</strong> to analyze risk factors, trends, and disparities in adolescent suicide rates. The dashboard provides interactive visualizations to support mental health awareness, policy-making, and prevention strategies.
          </p>
          <ul className="space-y-2 mt-6 text-gray-600 dark:text-gray-300">
            <li className="flex items-start gap-2">
              <span className="text-blue-500">✅</span>
              <span><strong>Data-Driven Insights:</strong> Analyzes risk factors including socioeconomic status, bullying, social media use, and mental health disorders.</span>
            </li>
            <li className="flex items-start gap-2">
              <span className="text-blue-500">✅</span>
              <span><strong>Machine Learning Predictions:</strong> Implements predictive modeling to identify high-risk populations.</span>
            </li>
          </ul>
        </div>

        <div className="space-y-8">
          <div className="bg-white dark:bg-zinc-900 border border-gray-200 dark:border-zinc-800 p-8 rounded-2xl shadow-sm hover:shadow-md transition-shadow">
            <h2 className="text-2xl font-bold mb-4 flex items-center gap-2">
              <span>📊</span> Dataset
            </h2>
            <p className="text-gray-600 dark:text-gray-300 mb-4 leading-relaxed">
              This dashboard utilizes the Youth Behavioral Risk Factor Surveillance System (YBRFSS) 2023 dataset to uncover patterns and identify at-risk demographics.
            </p>
          </div>

          <div className="bg-gradient-to-br from-indigo-500 to-purple-600 text-white p-8 rounded-2xl shadow-md">
            <h2 className="text-2xl font-bold mb-4">Tech Stack 🛠</h2>
            <div className="flex flex-wrap gap-2 text-sm font-medium">
              <span className="bg-white/20 px-3 py-1.5 rounded-full backdrop-blur-sm">Python</span>
              <span className="bg-white/20 px-3 py-1.5 rounded-full backdrop-blur-sm">Pandas</span>
              <span className="bg-white/20 px-3 py-1.5 rounded-full backdrop-blur-sm">Scikit-learn</span>
              <span className="bg-white/20 px-3 py-1.5 rounded-full backdrop-blur-sm">Plotly</span>
              <span className="bg-white/20 px-3 py-1.5 rounded-full backdrop-blur-sm">Next.js &amp; React</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
