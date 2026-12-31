export default function BrandMark({ size = 24, className = '' }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 28 28"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
      className={className}
    >
      {/* Precision geometric rising aperture / sightline mark */}
      <rect
        x="3.5"
        y="15.5"
        width="4.5"
        height="9"
        rx="1.2"
        fill="currentColor"
        fillOpacity="0.45"
      />
      <rect
        x="11.75"
        y="10.5"
        width="4.5"
        height="14"
        rx="1.2"
        fill="currentColor"
        fillOpacity="0.72"
      />
      <rect
        x="20"
        y="4.5"
        width="4.5"
        height="20"
        rx="1.2"
        fill="currentColor"
      />
      {/* Crisp sightline vector ascending across peaks */}
      <path
        d="M3 13.5L13.8 7.5L23.5 3"
        stroke="var(--accent)"
        strokeWidth="2.1"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <circle cx="23.5" cy="3" r="2.2" fill="var(--accent)" />
    </svg>
  );
}
