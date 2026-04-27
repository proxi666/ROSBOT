import { cn } from '../../lib/utils';

const HolographicContainer = ({ children, className }) => {
  return (
    <div className={cn('flex min-h-0 flex-col overflow-hidden rounded-lg border border-slate-200 bg-white shadow-sm', className)}>
      {children}
    </div>
  );
};

export default HolographicContainer;

