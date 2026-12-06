import { useEffect, useMemo, useRef } from 'react';
import cytoscape from 'cytoscape';
import { TYPE_COLORS, type GraphElement } from '../types';

interface GraphViewProps {
  elements: GraphElement[];
}

export default function GraphView({ elements }: GraphViewProps) {
  const containerRef = useRef<HTMLDivElement>(null);

  // Entity types present in the graph, for the legend
  const types = useMemo(() => {
    const present = new Set(elements.filter((e) => !e.data.source).map((e) => e.data.type || 'Concept'));
    return Object.keys(TYPE_COLORS).filter((t) => present.has(t));
  }, [elements]);

  useEffect(() => {
    if (!containerRef.current || elements.length === 0) return;

    const cy = cytoscape({
      container: containerRef.current,
      elements: elements,
      wheelSensitivity: 0.3,
      style: [
        {
          selector: 'node',
          style: {
            'background-color': TYPE_COLORS.Concept,
            'label': 'data(label)',
            'color': '#1e293b',
            'font-size': '11px',
            'font-weight': 600,
            'text-valign': 'bottom',
            'text-halign': 'center',
            'text-margin-y': 5,
            'text-wrap': 'wrap',
            'text-max-width': '110px',
            'width': 26,
            'height': 26,
            'border-width': 2,
            'border-color': '#ffffff',
          }
        },
        ...Object.entries(TYPE_COLORS).map(([type, color]) => ({
          selector: `node[type = "${type}"]`,
          style: { 'background-color': color },
        })),
        {
          // Entities linked from the question: where the graph traversal started
          selector: 'node[?seed]',
          style: {
            'width': 38,
            'height': 38,
            'border-width': 4,
            'border-color': '#0f172a',
            'font-size': '12px',
            'font-weight': 700,
          }
        },
        {
          selector: 'edge',
          style: {
            'width': 1.6,
            'line-color': '#cbd5e1',
            'target-arrow-color': '#94a3b8',
            'target-arrow-shape': 'triangle',
            'curve-style': 'bezier',
            'label': 'data(label)',
            'font-size': '8px',
            'color': '#475569',
            'text-rotation': 'autorotate',
            'text-background-color': '#ffffff',
            'text-background-opacity': 0.85,
            'text-background-padding': '1px',
          }
        },
        {
          selector: 'edge[hop = 1]',
          style: { 'line-color': '#818cf8', 'target-arrow-color': '#6366f1', 'width': 2.2 }
        },
        {
          // Facts cited in the answer: the reasoning path
          selector: 'edge[?cited]',
          style: {
            'line-color': '#c026d3',
            'target-arrow-color': '#c026d3',
            'width': 4.5,
            'font-size': '10px',
            'font-weight': 700,
            'color': '#86198f',
            'z-index': 10,
          }
        }
      ],
      layout: {
        name: 'cose',
        animate: false,
        fit: true,
        padding: 30,
        randomize: false,
        idealEdgeLength: () => 110,
        nodeRepulsion: () => 600000,
        edgeElasticity: () => 100,
        gravity: 60,
        numIter: 1500,
        componentSpacing: 80,
      }
    });

    // Keep the graph fitted when the panel is resized
    const observer = new ResizeObserver(() => {
      cy.resize();
      cy.fit(undefined, 30);
    });
    observer.observe(containerRef.current);

    return () => {
      observer.disconnect();
      cy.destroy();
    };
  }, [elements]);

  return (
    <div className="relative w-full h-full rounded-lg overflow-hidden bg-white">
      <div ref={containerRef} className="w-full h-full" />
      {types.length > 0 && (
        <div className="absolute bottom-2 left-2 flex flex-wrap gap-x-3 gap-y-1 bg-white/90 backdrop-blur px-2.5 py-1.5 rounded-md border border-slate-200 text-[11px] text-slate-600">
          {types.map((type) => (
            <span key={type} className="flex items-center gap-1">
              <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: TYPE_COLORS[type] }} />
              {type}
            </span>
          ))}
          {elements.some((e) => e.data.seed) && (
            <span className="flex items-center gap-1">
              <span className="w-2.5 h-2.5 rounded-full border-2 border-slate-900" />
              linked from question
            </span>
          )}
          {elements.some((e) => e.data.cited) && (
            <span className="flex items-center gap-1">
              <span className="w-4 h-1 rounded-full bg-fuchsia-600" />
              cited in the answer
            </span>
          )}
        </div>
      )}
    </div>
  );
}
