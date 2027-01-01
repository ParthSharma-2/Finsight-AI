/**
 * FinSight Delta (Δ) Brand Mark
 * Vector match of the approved Logoipsum open delta mark.
 * Uses var(--accent): #818CF8 (dark graphite) / #3730A3 (warm paper light).
 */
export default function BrandMark({ size = 24, className = '' }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 64 56"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
      className={className}
    >
      {/* Exact symmetric three-part open rounded delta (Δ) */}
      <path
        d="M30.4 2.2C30.4 1.3 29.3 0.9 28.7 1.5L7.1 26.2C0.8 33.4 5.9 44.6 15.4 44.6H15.9L21.9 37.9H15.6C12.7 37.9 11.2 34.4 13.1 32.2L28.5 14.5C29.7 13.1 30.4 11.3 30.4 9.5V2.2Z"
        fill="var(--accent)"
      />
      <path
        d="M33.6 2.2C33.6 1.3 34.7 0.9 35.3 1.5L56.9 26.2C63.2 33.4 58.1 44.6 48.6 44.6H48.1L42.1 37.9H48.4C51.3 37.9 52.8 34.4 50.9 32.2L35.5 14.5C34.3 13.1 33.6 11.3 33.6 9.5V2.2Z"
        fill="var(--accent)"
      />
      <path
        d="M17.2 44.6L21.2 40.1C21.6 39.7 22.1 39.5 22.6 39.5H41.4C41.9 39.5 42.4 39.7 42.8 40.1L46.8 44.6H17.2Z"
        fill="var(--accent)"
      />
    </svg>
  );
}
