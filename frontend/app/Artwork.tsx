export function Logo() {
  return (
    <svg viewBox="0 0 40 40" width="33" height="33" aria-hidden="true">
      <path fill="#5530df" d="m2 26 18 9 18-9v4L20 39 2 30z" />
      <path fill="#9169ff" d="m2 18 18 9 18-9v5l-18 9-18-9z" />
      <path fill="#7047f6" d="M1 12 20 2l19 10-19 10z" />
    </svg>
  );
}

export function Artwork() {
  return (
    <svg className="artwork" viewBox="0 0 680 132" fill="none" aria-hidden="true">
      <defs>
        <linearGradient id="wave">
          <stop stopColor="#97b7ff" stopOpacity="0" />
          <stop offset=".23" stopColor="#87a2fc" />
          <stop offset=".5" stopColor="#9957ff" />
          <stop offset=".77" stopColor="#ab81ff" />
          <stop offset="1" stopColor="#d8b4ff" stopOpacity="0" />
        </linearGradient>
        <linearGradient id="surface" x2="1" y2=".7">
          <stop stopColor="#bfa9ff" /><stop offset="1" stopColor="#7948ff" />
        </linearGradient>
        <linearGradient id="edge">
          <stop stopColor="#8e68ff" /><stop offset=".49" stopColor="#6939f0" />
          <stop offset=".51" stopColor="#5427d8" /><stop offset="1" stopColor="#7646f7" />
        </linearGradient>
        <radialGradient id="glow">
          <stop stopColor="#d4c6ff" stopOpacity=".68" /><stop offset="1" stopColor="#ede6ff" stopOpacity="0" />
        </radialGradient>
      </defs>
      <ellipse cx="340" cy="72" rx="212" ry="66" fill="url(#glow)" />
      <g stroke="url(#wave)" strokeWidth=".85" opacity=".46">
        {Array.from({ length: 29 }, (_, n) => (
          <path key={n} d={`M0 ${79-n} C118 ${-14+n*5} 143 ${173-n*5} 247 ${70-n} S376 ${127-n*3} 458 ${69+n} S564 ${-11+n*5} 680 ${74-n}`} />
        ))}
      </g>
      <g fill="#9763ff">
        <path d="M406 23q1 9 9 10-8 1-9 10-1-9-9-10 8-1 9-10M282 69q1 6 6 7-5 1-6 7-1-6-6-7 5-1 6-7" />
        <circle cx="249" cy="24" r="2.4" /><circle cx="464" cy="60" r="2" />
        <circle cx="200" cy="105" r="2" /><circle cx="499" cy="98" r="2.6" />
      </g>
      <g transform="translate(340 49)" className="sheets">
        {[36, 18, 0].map((y) => (
          <g key={y} transform={`translate(0 ${y})`}>
            <path fill="url(#edge)" d="M-44 0h88v5q0 3-5 6L7 28q-7 4-14 0l-32-17q-5-3-5-6z" />
            <path fill="url(#surface)" stroke="#e7dcff" strokeWidth="1.2" d="M-39-6-7-23q7-4 14 0L39-6q10 6 0 12L7 23q-7 4-14 0L-39 6q-10-6 0-12z" />
          </g>
        ))}
        <path fill="white" d="M0-13Q2-3 19 0 2 3 0 13-2 3-19 0-2-3 0-13" />
      </g>
    </svg>
  );
}
