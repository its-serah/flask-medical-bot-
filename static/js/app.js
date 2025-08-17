/**
 * MedBot - Professional Medical AI Assistant
 * Main JavaScript application file
 */

// Global app configuration
const MedBot = {
    version: '1.0.0',
    apiBaseUrl: '/api',
    debugMode: false,
    
    // API endpoints
    endpoints: {
        chat: '/api/chat',
        quickAnswer: '/api/quick_answer',
        systemStatus: '/api/system_status',
        clearConversation: '/api/clear_conversation',
        clearCache: '/api/clear_cache',
        healthCheck: '/api/health',
        recentActivity: '/api/recent_activity',
        restartModel: '/api/restart_model'
    }
};

// Utility functions
const Utils = {
    /**
     * Debounce function calls
     */
    debounce: function(func, wait, immediate) {
        let timeout;
        return function executedFunction(...args) {
            const later = () => {
                timeout = null;
                if (!immediate) func(...args);
            };
            const callNow = immediate && !timeout;
            clearTimeout(timeout);
            timeout = setTimeout(later, wait);
            if (callNow) func(...args);
        };
    },

    /**
     * Format timestamp for display
     */
    formatTimestamp: function(timestamp) {
        const date = new Date(timestamp);
        const now = new Date();
        const diffInSeconds = Math.floor((now - date) / 1000);

        if (diffInSeconds < 60) {
            return 'Just now';
        } else if (diffInSeconds < 3600) {
            const minutes = Math.floor(diffInSeconds / 60);
            return `${minutes} minute${minutes > 1 ? 's' : ''} ago`;
        } else if (diffInSeconds < 86400) {
            const hours = Math.floor(diffInSeconds / 3600);
            return `${hours} hour${hours > 1 ? 's' : ''} ago`;
        } else {
            return date.toLocaleDateString() + ' ' + date.toLocaleTimeString();
        }
    },

    /**
     * Sanitize HTML content
     */
    sanitizeHtml: function(str) {
        const temp = document.createElement('div');
        temp.textContent = str;
        return temp.innerHTML;
    },

    /**
     * Show notification toast
     */
    showNotification: function(message, type = 'info', duration = 5000) {
        // Create notification element
        const notification = document.createElement('div');
        notification.className = `alert alert-${type} alert-dismissible fade show position-fixed`;
        notification.style.cssText = `
            top: 20px;
            right: 20px;
            z-index: 9999;
            max-width: 350px;
            animation: slideInRight 0.3s ease;
        `;
        
        notification.innerHTML = `
            <div class="d-flex align-items-center">
                <i class="fas ${this.getNotificationIcon(type)} me-2"></i>
                <div class="flex-grow-1">${message}</div>
                <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
            </div>
        `;

        document.body.appendChild(notification);

        // Auto-remove after duration
        setTimeout(() => {
            if (notification.parentNode) {
                notification.remove();
            }
        }, duration);

        return notification;
    },

    /**
     * Get notification icon based on type
     */
    getNotificationIcon: function(type) {
        const icons = {
            'success': 'fa-check-circle',
            'danger': 'fa-exclamation-triangle',
            'warning': 'fa-exclamation-circle',
            'info': 'fa-info-circle'
        };
        return icons[type] || 'fa-info-circle';
    },

    /**
     * Copy text to clipboard
     */
    copyToClipboard: function(text) {
        if (navigator.clipboard && window.isSecureContext) {
            return navigator.clipboard.writeText(text);
        } else {
            // Fallback for older browsers
            const textArea = document.createElement('textarea');
            textArea.value = text;
            textArea.style.position = 'fixed';
            textArea.style.left = '-999999px';
            textArea.style.top = '-999999px';
            document.body.appendChild(textArea);
            textArea.focus();
            textArea.select();
            
            return new Promise((resolve, reject) => {
                document.execCommand('copy') ? resolve() : reject();
                textArea.remove();
            });
        }
    },

    /**
     * Format file size
     */
    formatFileSize: function(bytes) {
        if (bytes === 0) return '0 Bytes';
        const k = 1024;
        const sizes = ['Bytes', 'KB', 'MB', 'GB'];
        const i = Math.floor(Math.log(bytes) / Math.log(k));
        return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
    }
};

// API service
const ApiService = {
    /**
     * Make API request with error handling
     */
    request: async function(url, options = {}) {
        const defaultOptions = {
            headers: {
                'Content-Type': 'application/json',
                'Accept': 'application/json'
            }
        };

        const config = { ...defaultOptions, ...options };
        
        try {
            const response = await fetch(url, config);
            const data = await response.json();

            if (!response.ok) {
                throw new Error(data.error || `HTTP error! status: ${response.status}`);
            }

            return data;
        } catch (error) {
            if (MedBot.debugMode) {
                console.error('API Request failed:', error);
            }
            throw error;
        }
    },

    /**
     * Check system health
     */
    healthCheck: async function() {
        return this.request(MedBot.endpoints.healthCheck);
    },

    /**
     * Get system status
     */
    getSystemStatus: async function() {
        return this.request(MedBot.endpoints.systemStatus);
    },

    /**
     * Send chat message
     */
    sendChatMessage: async function(message, options = {}) {
        const payload = {
            message,
            temperature: options.temperature || 0.7,
            max_tokens: options.maxTokens || 512,
            ...options
        };

        return this.request(MedBot.endpoints.chat, {
            method: 'POST',
            body: JSON.stringify(payload)
        });
    },

    /**
     * Clear conversation
     */
    clearConversation: async function() {
        return this.request(MedBot.endpoints.clearConversation, {
            method: 'POST'
        });
    },

    /**
     * Clear system cache
     */
    clearCache: async function() {
        return this.request(MedBot.endpoints.clearCache, {
            method: 'POST'
        });
    }
};

// Loading management
const LoadingManager = {
    loaders: new Map(),

    show: function(element, message = 'Loading...') {
        if (typeof element === 'string') {
            element = document.getElementById(element);
        }

        if (!element) return;

        const loaderId = 'loader_' + Date.now();
        const loader = document.createElement('div');
        loader.className = 'text-center py-3';
        loader.innerHTML = `
            <div class="spinner-border text-primary" role="status">
                <span class="visually-hidden">${message}</span>
            </div>
            <div class="mt-2 text-muted small">${message}</div>
        `;

        const originalContent = element.innerHTML;
        element.innerHTML = '';
        element.appendChild(loader);

        this.loaders.set(loaderId, {
            element: element,
            originalContent: originalContent
        });

        return loaderId;
    },

    hide: function(loaderId) {
        if (!this.loaders.has(loaderId)) return;

        const loader = this.loaders.get(loaderId);
        loader.element.innerHTML = loader.originalContent;
        this.loaders.delete(loaderId);
    }
};

// Performance monitoring
const PerformanceMonitor = {
    metrics: {
        apiRequests: [],
        pageLoadTime: null,
        memoryUsage: null
    },

    init: function() {
        // Record page load time
        window.addEventListener('load', () => {
            this.metrics.pageLoadTime = performance.now();
            if (MedBot.debugMode) {
                console.log(`Page loaded in ${this.metrics.pageLoadTime.toFixed(2)}ms`);
            }
        });

        // Monitor memory usage if available
        if (performance.memory) {
            setInterval(() => {
                this.metrics.memoryUsage = {
                    used: performance.memory.usedJSHeapSize,
                    total: performance.memory.totalJSHeapSize,
                    limit: performance.memory.jsHeapSizeLimit,
                    timestamp: Date.now()
                };
            }, 30000); // Every 30 seconds
        }
    },

    recordApiRequest: function(url, duration, success = true) {
        this.metrics.apiRequests.push({
            url,
            duration,
            success,
            timestamp: Date.now()
        });

        // Keep only last 100 requests
        if (this.metrics.apiRequests.length > 100) {
            this.metrics.apiRequests.shift();
        }
    },

    getAverageResponseTime: function() {
        if (this.metrics.apiRequests.length === 0) return 0;
        
        const successful = this.metrics.apiRequests.filter(req => req.success);
        const total = successful.reduce((sum, req) => sum + req.duration, 0);
        return successful.length > 0 ? total / successful.length : 0;
    },

    getErrorRate: function() {
        if (this.metrics.apiRequests.length === 0) return 0;
        
        const errors = this.metrics.apiRequests.filter(req => !req.success);
        return (errors.length / this.metrics.apiRequests.length) * 100;
    }
};

// Theme management
const ThemeManager = {
    currentTheme: 'light',

    init: function() {
        // Load saved theme
        const savedTheme = localStorage.getItem('medbot_theme');
        if (savedTheme) {
            this.setTheme(savedTheme);
        }
    },

    setTheme: function(theme) {
        this.currentTheme = theme;
        document.documentElement.setAttribute('data-theme', theme);
        localStorage.setItem('medbot_theme', theme);
        
        // Update theme toggle buttons
        const toggleBtns = document.querySelectorAll('.theme-toggle');
        toggleBtns.forEach(btn => {
            btn.textContent = theme === 'light' ? '🌙' : '☀️';
            btn.title = theme === 'light' ? 'Switch to dark mode' : 'Switch to light mode';
        });
    },

    toggle: function() {
        const newTheme = this.currentTheme === 'light' ? 'dark' : 'light';
        this.setTheme(newTheme);
    }
};

// Accessibility helpers
const Accessibility = {
    init: function() {
        this.setupKeyboardNavigation();
        this.setupScreenReaderSupport();
    },

    setupKeyboardNavigation: function() {
        // Handle Escape key to close modals
        document.addEventListener('keydown', (e) => {
            if (e.key === 'Escape') {
                const activeModal = document.querySelector('.modal.show');
                if (activeModal) {
                    const modal = bootstrap.Modal.getInstance(activeModal);
                    if (modal) modal.hide();
                }
            }
        });

        // Skip to main content link
        const skipLink = document.createElement('a');
        skipLink.href = '#main-content';
        skipLink.textContent = 'Skip to main content';
        skipLink.className = 'sr-only sr-only-focusable btn btn-primary';
        skipLink.style.cssText = `
            position: absolute;
            top: -40px;
            left: 10px;
            z-index: 9999;
        `;
        
        skipLink.addEventListener('focus', () => {
            skipLink.style.top = '10px';
        });
        
        skipLink.addEventListener('blur', () => {
            skipLink.style.top = '-40px';
        });

        document.body.prepend(skipLink);
    },

    setupScreenReaderSupport: function() {
        // Announce page changes for SPAs
        const announcer = document.createElement('div');
        announcer.setAttribute('aria-live', 'polite');
        announcer.setAttribute('aria-atomic', 'true');
        announcer.className = 'sr-only';
        announcer.id = 'page-announcer';
        document.body.appendChild(announcer);
    },

    announce: function(message) {
        const announcer = document.getElementById('page-announcer');
        if (announcer) {
            announcer.textContent = '';
            setTimeout(() => {
                announcer.textContent = message;
            }, 100);
        }
    }
};

// Initialize app when DOM is ready
document.addEventListener('DOMContentLoaded', function() {
    // Initialize core modules
    PerformanceMonitor.init();
    ThemeManager.init();
    Accessibility.init();

    // Global error handling
    window.addEventListener('unhandledrejection', function(e) {
        if (MedBot.debugMode) {
            console.error('Unhandled promise rejection:', e.reason);
        }
        
        Utils.showNotification(
            'An unexpected error occurred. Please try again.',
            'danger'
        );
    });

    // Network status monitoring
    window.addEventListener('online', () => {
        Utils.showNotification('Connection restored', 'success', 3000);
    });

    window.addEventListener('offline', () => {
        Utils.showNotification('Connection lost. Some features may be unavailable.', 'warning');
    });

    // Performance monitoring wrapper for API requests
    const originalFetch = window.fetch;
    window.fetch = function(...args) {
        const start = performance.now();
        const url = args[0];
        
        return originalFetch(...args).then(response => {
            const duration = performance.now() - start;
            PerformanceMonitor.recordApiRequest(url, duration, response.ok);
            return response;
        }).catch(error => {
            const duration = performance.now() - start;
            PerformanceMonitor.recordApiRequest(url, duration, false);
            throw error;
        });
    };

    // Auto-save form data (for longer forms)
    const forms = document.querySelectorAll('form[data-autosave]');
    forms.forEach(form => {
        const formId = form.id || 'form_' + Date.now();
        const savedData = localStorage.getItem(`medbot_form_${formId}`);
        
        if (savedData) {
            try {
                const data = JSON.parse(savedData);
                Object.keys(data).forEach(key => {
                    const input = form.querySelector(`[name="${key}"]`);
                    if (input) input.value = data[key];
                });
            } catch (e) {
                console.warn('Failed to restore form data:', e);
            }
        }

        // Save on input
        const saveFormData = Utils.debounce(() => {
            const formData = new FormData(form);
            const data = {};
            for (let [key, value] of formData.entries()) {
                data[key] = value;
            }
            localStorage.setItem(`medbot_form_${formId}`, JSON.stringify(data));
        }, 1000);

        form.addEventListener('input', saveFormData);
        
        // Clear on submit
        form.addEventListener('submit', () => {
            localStorage.removeItem(`medbot_form_${formId}`);
        });
    });

    console.log(`🩺 MedBot v${MedBot.version} initialized`);
});

// Make utilities globally available
window.MedBot = MedBot;
window.Utils = Utils;
window.ApiService = ApiService;
window.LoadingManager = LoadingManager;
