export default function ApplicationLogo({ className = '', ...props }) {
    return (
        <svg {...props} className={className} viewBox="0 0 40 40" aria-hidden="true">
            <rect width="40" height="40" rx="10" className="fill-indigo-600" />
            <path
                d="M11 26V14l6 7 6-7v12M27 14v12"
                fill="none"
                stroke="white"
                strokeWidth="3"
                strokeLinecap="round"
                strokeLinejoin="round"
            />
        </svg>
    );
}
